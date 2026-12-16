/**
 * @file a2f_wrapper.cpp
 * @brief C API wrapper implementation for Audio2Face-3D-SDK
 */

#include "a2f_wrapper.h"
#include "audio2face/audio2face.h"
#include "audio2emotion/audio2emotion.h"
#include "audio2x/cuda_utils.h"

#include <algorithm>
#include <mutex>
#include <atomic>
#include <map>
#include <vector>
#include <string>
#include <memory>
#include <cstring>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>

// Summary-level timing: one-time or per-session logs (always on)
#define A2F_LOG_TIMING_SUMMARY(fmt, ...) fprintf(stderr, "[A2F TIMING] " fmt "\n", ##__VA_ARGS__)

// Verbose per-execute timing (compile-time flag, default OFF)
#ifndef A2F_TIMING_VERBOSE
#define A2F_TIMING_VERBOSE 0
#endif

#if A2F_TIMING_VERBOSE
#define A2F_LOG_TIMING(fmt, ...) fprintf(stderr, "[A2F TIMING] " fmt "\n", ##__VA_ARGS__)
#else
#define A2F_LOG_TIMING(fmt, ...) ((void)0)
#endif

//
// Thread-local error message storage
//

static thread_local std::string g_lastErrorMessage;
// 1.0.2: adds a2f_session_set_callback_v2 delivering post-processed 10D A2E emotions alongside blendshape frames.
static const char* A2F_VERSION = "1.0.2";

// Solver choice for contexts created next (a2f_set_gpu_blendshape_solver). CPU by default.
static std::atomic<bool> g_useGpuBlendshapeSolver{false};

// Live contexts. CUDA graph recording assumes a single context in the process (see a2f_set_cuda_graphs).
static std::atomic<int> g_liveContexts{0};

static void SetLastError(const std::string& msg) {
    g_lastErrorMessage = msg;
}

static void SetLastError(const std::error_code& ec) {
    g_lastErrorMessage = ec.message();
}

//
// Utility: Custom deleter for SDK objects
//

struct Destroyer {
    template <typename T>
    void operator()(T* obj) const {
        if (obj) obj->Destroy();
    }
};

template <typename T>
using UniquePtr = std::unique_ptr<T, Destroyer>;

template <typename T>
UniquePtr<T> ToUniquePtr(T* ptr) {
    return UniquePtr<T>(ptr);
}

//
// Internal structures
//

struct A2FSession;  // Forward declaration

struct A2FContext {
    // SDK components
    UniquePtr<nva2f::IBlendshapeExecutorBundle> bundle;
    UniquePtr<nva2f::IDiffusionModel::IGeometryModelInfo> modelInfo;
    UniquePtr<nva2f::IDiffusionModel::IBlendshapeSolveModelInfo> blendshapeSolveModelInfo;

    // A2E (Audio2Emotion) components
    UniquePtr<nva2e::IClassifierModel::IEmotionModelInfo> a2eModelInfo;
    UniquePtr<nva2e::IEmotionExecutor> emotionExecutor;
    bool a2eEnabled = false;
    std::string a2eModelPath;

    // Cached blendshape names
    std::vector<std::string> blendshapeNames;
    std::vector<const char*> blendshapeNamePtrs;  // For C API
    std::size_t weightCount = 0;

    // Configuration
    std::string modelPath;
    int deviceId = 0;
    std::size_t identityIndex = 0;
    bool useConstantNoise = true;
    // Blendshape solve on the GPU (a2f_set_gpu_blendshape_solver). Results are copied back to deviceWeightsHost.
    bool useGpuSolver = false;
    std::vector<float> deviceWeightsHost;
    std::vector<float> emotionHostScratch;

    // Thread safety
    std::mutex mutex;
    std::atomic<int> sessionCount{0};

    // Active session for callback routing
    A2FSession* activeSession = nullptr;

    // Preferred emotion values per track. The A2E executor keeps a view into them across sessions, so they live here.
    std::map<std::size_t, std::vector<float>> preferredEmotionByTrack;

    // State
    bool initialized = false;
};

struct A2FEmotionSample {
    std::int64_t timestamp = 0;
    std::vector<float> values;
};

struct A2FSession {
    A2FContext* context = nullptr;
    std::size_t trackIndex = 0;

    // Callback state
    A2FFrameCallback callback = nullptr;
    void* userData = nullptr;
    A2FFrameCallbackV2 callbackV2 = nullptr;
    void* userDataV2 = nullptr;

    // Frame buffer for results
    std::vector<float> frameWeights;
    std::vector<float> frameEmotions;

    // Post-processed A2E emotion samples captured per emotion execution (timestamp in 16kHz audio samples)
    std::mutex emotionTimelineMutex;
    std::vector<A2FEmotionSample> emotionTimeline;

    // Skin parameters (cached for apply during execute)
    nva2f::AnimatorSkinParams skinParams{};
    bool skinParamsSet = false;

    // Tongue parameters (cached for apply during execute)
    nva2f::AnimatorTongueParams tongueParams{};
    bool tongueParamsSet = false;

    // a2f_session_set_emotion_params turned the preferred emotion on for this track
    bool preferredEmotionSet = false;

    // Audio tracking for emotion timestamp sync
    std::atomic<size_t> totalSamplesPushed{0};
    std::atomic<bool> neutralEmotionAccumulated{false};  // For A2E disabled mode

    // State
    std::atomic<bool> audioFinalized{false};
    std::atomic<bool> emotionInitialized{false};
    std::atomic<bool> emotionAccumulatorClosed{false};

    // Thread safety
    std::mutex mutex;
};

//
// SDK callback adapter
//

static bool SdkEmotionResultsCallback(
    void* userdata,
    const nva2e::IEmotionExecutor::Results& results
) {
    auto* context = static_cast<A2FContext*>(userdata);
    if (!context || !context->bundle) {
        return false;
    }

    auto& emotionAccumulator = context->bundle->GetEmotionAccumulator(results.trackIndex);
    const auto accErr = emotionAccumulator.Accumulate(
        results.timeStampCurrentFrame, results.emotions, results.cudaStream
    );
    if (accErr) {
        SetLastError(accErr);
        return false;
    }

    auto* session = context->activeSession;
    bool bWantsEmotions = false;
    if (session) {
        std::lock_guard<std::mutex> lock(session->mutex);
        bWantsEmotions = (session->callbackV2 != nullptr);
    }
    if (bWantsEmotions) {
        const std::size_t emoCount = results.emotions.Size();
        if (emoCount > 0) {
            context->emotionHostScratch.resize(emoCount);
            const auto copyErr = nva2x::CopyDeviceToHost(
                nva2x::HostTensorFloatView{context->emotionHostScratch.data(), emoCount},
                results.emotions,
                results.cudaStream
            );
            if (!copyErr && cudaStreamSynchronize(results.cudaStream) == cudaSuccess) {
                A2FEmotionSample sample;
                sample.timestamp = results.timeStampCurrentFrame;
                sample.values = context->emotionHostScratch;
                for (float& v : sample.values) {
                    if (std::isnan(v) || std::isinf(v)) {
                        v = 0.0f;
                    }
                }
                std::lock_guard<std::mutex> lock(session->emotionTimelineMutex);
                if (!session->emotionTimeline.empty() && session->emotionTimeline.back().timestamp == sample.timestamp) {
                    session->emotionTimeline.back().values = std::move(sample.values);
                } else {
                    session->emotionTimeline.push_back(std::move(sample));
                }
            }
        }
    }
    return true;
}

static void SampleEmotionTimeline(A2FSession* session, std::int64_t timestamp, std::vector<float>& outEmotions) {
    outEmotions.clear();
    std::lock_guard<std::mutex> lock(session->emotionTimelineMutex);
    const auto& tl = session->emotionTimeline;
    if (tl.empty()) {
        return;
    }
    if (timestamp <= tl.front().timestamp) {
        outEmotions = tl.front().values;
        return;
    }
    if (timestamp >= tl.back().timestamp) {
        outEmotions = tl.back().values;
        return;
    }
    auto it = std::lower_bound(tl.begin(), tl.end(), timestamp,
        [](const A2FEmotionSample& s, std::int64_t ts) { return s.timestamp < ts; });
    if (it == tl.begin() || it->timestamp == timestamp) {
        outEmotions = it->values;
        return;
    }
    const auto& next = *it;
    const auto& prev = *(it - 1);
    if (prev.values.size() != next.values.size() || next.timestamp <= prev.timestamp) {
        outEmotions = next.values;
        return;
    }
    const double alpha = static_cast<double>(timestamp - prev.timestamp) /
                         static_cast<double>(next.timestamp - prev.timestamp);
    const float fAlpha = static_cast<float>(alpha < 0.0 ? 0.0 : (alpha > 1.0 ? 1.0 : alpha));
    outEmotions.resize(next.values.size());
    for (std::size_t i = 0; i < next.values.size(); ++i) {
        outEmotions[i] = prev.values[i] + (next.values[i] - prev.values[i]) * fAlpha;
    }
}

static void DeliverFrame(A2FContext* context, std::int64_t timeStampCurrentFrame, const float* srcData, std::size_t weightCount) {
    auto* session = context->activeSession;
    if (!session) {
        return;
    }

    A2FFrameCallback cbV1 = nullptr;
    void* udV1 = nullptr;
    A2FFrameCallbackV2 cbV2 = nullptr;
    void* udV2 = nullptr;
    {
        std::lock_guard<std::mutex> lock(session->mutex);
        cbV1 = session->callback;
        udV1 = session->userData;
        cbV2 = session->callbackV2;
        udV2 = session->userDataV2;
    }
    if (!cbV1 && !cbV2) {
        return;
    }

    const double timeCode = static_cast<double>(timeStampCurrentFrame) / 16000.0;

    // Copy weights to session buffer (so callback receives stable pointer)
    session->frameWeights.resize(weightCount);
    std::copy(srcData, srcData + weightCount, session->frameWeights.begin());

    // NaN/Inf safeguard: replace with 0.0 and log once
    {
        static std::atomic<int> nanWarnCount{0};
        bool hasNan = false;
        for (size_t i = 0; i < weightCount; ++i) {
            if (std::isnan(session->frameWeights[i]) || std::isinf(session->frameWeights[i])) {
                session->frameWeights[i] = 0.0f;
                hasNan = true;
            }
        }
        if (hasNan) {
            int cnt = nanWarnCount.fetch_add(1);
            if (cnt < 5) {
                fprintf(stderr, "[A2F WARNING] NaN/Inf detected in blendshape weights at t=%.3f, replaced with 0.0\n",
                        timeCode);
            }
        }
    }

    if (cbV2) {
        SampleEmotionTimeline(session, timeStampCurrentFrame, session->frameEmotions);
        A2FBlendshapeFrameV2 frameV2;
        frameV2.time_code = timeCode;
        frameV2.weight_count = weightCount;
        frameV2.weights = session->frameWeights.data();
        frameV2.emotion_count = session->frameEmotions.size();
        frameV2.emotions = session->frameEmotions.empty() ? nullptr : session->frameEmotions.data();
        cbV2(udV2, &frameV2);
        return;
    }

    A2FBlendshapeFrame frame;
    frame.time_code = timeCode;
    frame.weight_count = weightCount;
    frame.weights = session->frameWeights.data();
    cbV1(udV1, &frame);
}

static void SdkHostResultsCallback(
    void* userdata,
    const nva2f::IBlendshapeExecutor::HostResults& results,
    std::error_code errorCode
) {
    // userdata is now A2FContext*, not A2FSession*
    auto* context = static_cast<A2FContext*>(userdata);
    if (!context || !context->activeSession) {
        return;
    }
    if (errorCode) {
        SetLastError(errorCode);
        return;
    }
    DeliverFrame(context, results.timeStampCurrentFrame, results.weights.Data(), results.weights.Size());
}

// GPU solver: the weights are on the device; copy them back on the results stream before handing them out.
static bool SdkDeviceResultsCallback(void* userdata, const nva2f::IBlendshapeExecutor::DeviceResults& results) {
    auto* context = static_cast<A2FContext*>(userdata);
    auto* session = context ? context->activeSession : nullptr;
    if (!session) {
        return true;
    }
    {
        std::lock_guard<std::mutex> lock(session->mutex);
        if (!session->callback && !session->callbackV2) {
            return true;
        }
    }
    const std::size_t count = results.weights.Size();
    context->deviceWeightsHost.resize(count);
    const auto copyErr = nva2x::CopyDeviceToHost(
        nva2x::HostTensorFloatView{context->deviceWeightsHost.data(), count}, results.weights, results.cudaStream);
    if (copyErr) {
        SetLastError(copyErr);
        return false;
    }
    if (cudaStreamSynchronize(results.cudaStream) != cudaSuccess) {
        SetLastError("cudaStreamSynchronize failed after GPU blendshape solve");
        return false;
    }
    DeliverFrame(context, results.timeStampCurrentFrame, context->deviceWeightsHost.data(), count);
    return true;
}


//
// Context Management Functions
//

extern "C" {

A2F_API A2FErrorCode a2f_context_create(
    const A2FContextConfig* config,
    A2FContext** out_context
) {
    if (!config || !out_context) {
        SetLastError("Invalid argument: config or out_context is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (!config->model_path) {
        SetLastError("Invalid argument: model_path is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    try {
        auto ctx = std::make_unique<A2FContext>();
        ctx->modelPath = config->model_path;
        ctx->deviceId = config->device_id;
        ctx->identityIndex = config->identity_index;
        ctx->useConstantNoise = (config->use_constant_noise != 0);
        ctx->useGpuSolver = g_useGpuBlendshapeSolver.load();

        // Initialize CUDA
        auto err = nva2x::SetCudaDeviceIfNeeded(ctx->deviceId);
        if (err) {
            SetLastError(err);
            return A2F_ERROR_CUDA_ERROR;
        }

        // Create blendshape executor bundle
        nva2f::IDiffusionModel::IGeometryModelInfo* rawModelInfoPtr = nullptr;
        nva2f::IDiffusionModel::IBlendshapeSolveModelInfo* rawBlendshapeSolveModelInfoPtr = nullptr;

        auto* rawBundle = nva2f::ReadDiffusionBlendshapeSolveExecutorBundle(
            1,  // nbTracks
            ctx->modelPath.c_str(),
            nva2f::IGeometryExecutor::ExecutionOption::SkinTongue,
            ctx->useGpuSolver,  // CPU by default (host results); GPU results come through SdkDeviceResultsCallback
            ctx->identityIndex,
            ctx->useConstantNoise,
            &rawModelInfoPtr,
            &rawBlendshapeSolveModelInfoPtr
        );

        if (!rawBundle) {
            SetLastError("Failed to create executor bundle from model: " + ctx->modelPath);
            return A2F_ERROR_MODEL_LOAD_FAILED;
        }

        ctx->bundle = ToUniquePtr(rawBundle);
        ctx->modelInfo = ToUniquePtr(rawModelInfoPtr);
        ctx->blendshapeSolveModelInfo = ToUniquePtr(rawBlendshapeSolveModelInfoPtr);

        // Get weight count
        auto& executor = ctx->bundle->GetExecutor();
        ctx->weightCount = executor.GetWeightCount();

        // Get blendshape names from solvers
        {
            nva2f::IBlendshapeSolver* skinSolver = nullptr;
            auto error = nva2f::GetExecutorSkinSolver(executor, 0, &skinSolver);
            if (!error && skinSolver) {
                int numPoses = skinSolver->NumBlendshapePoses();
                for (int i = 0; i < numPoses; ++i) {
                    const char* name = skinSolver->GetPoseName(i);
                    ctx->blendshapeNames.push_back(name ? name : "unknown");
                }
            }

            nva2f::IBlendshapeSolver* tongueSolver = nullptr;
            error = nva2f::GetExecutorTongueSolver(executor, 0, &tongueSolver);
            if (!error && tongueSolver) {
                int numPoses = tongueSolver->NumBlendshapePoses();
                for (int i = 0; i < numPoses; ++i) {
                    const char* name = tongueSolver->GetPoseName(i);
                    ctx->blendshapeNames.push_back(name ? name : "unknown");
                }
            }
        }

        // Fallback to generic names if no names found
        if (ctx->blendshapeNames.empty()) {
            for (std::size_t i = 0; i < ctx->weightCount; ++i) {
                ctx->blendshapeNames.push_back("blendshape_" + std::to_string(i));
            }
        }

        // Build C-compatible name array
        ctx->blendshapeNamePtrs.clear();
        for (const auto& name : ctx->blendshapeNames) {
            ctx->blendshapeNamePtrs.push_back(name.c_str());
        }

        // Set up the results callback ONCE at context creation time
        // This must be done BEFORE any Execute() calls, and cannot be changed afterwards
        {
            auto& executor = ctx->bundle->GetExecutor();
            auto callbackErr = ctx->useGpuSolver
                ? executor.SetResultsCallback(SdkDeviceResultsCallback, ctx.get())
                : executor.SetResultsCallback(SdkHostResultsCallback, ctx.get());
            if (callbackErr) {
                SetLastError(callbackErr);
                return A2F_ERROR_EXECUTION_FAILED;
            }
        }

        // Initialize A2E (Audio2Emotion) if enabled
        if (config->enable_audio2emotion && config->a2e_model_path) {
            ctx->a2eEnabled = true;
            ctx->a2eModelPath = config->a2e_model_path;

            // 1. Load A2E classifier model info
            auto* rawA2eModelInfo = nva2e::ReadClassifierModelInfo(ctx->a2eModelPath.c_str());
            if (!rawA2eModelInfo) {
                SetLastError("Failed to load A2E model from: " + ctx->a2eModelPath);
                return A2F_ERROR_A2E_INIT_FAILED;
            }
            ctx->a2eModelInfo = ToUniquePtr(rawA2eModelInfo);

            // 2. Create EmotionExecutor creation parameters
            nva2e::EmotionExecutorCreationParameters emotionParams;
            emotionParams.cudaStream = ctx->bundle->GetCudaStream().Data();
            emotionParams.nbTracks = 1;
            const auto sharedAudioAccumulator = &ctx->bundle->GetAudioAccumulator(0);
            emotionParams.sharedAudioAccumulators = &sharedAudioAccumulator;

            // 3. Get classifier-specific parameters from config (with defaults)
            size_t bufferLength = config->a2e_buffer_length > 0
                ? config->a2e_buffer_length : 10000;
            size_t frameRateNum = config->a2e_frame_rate_num > 0
                ? config->a2e_frame_rate_num : 30;
            size_t frameRateDen = config->a2e_frame_rate_den > 0
                ? config->a2e_frame_rate_den : 1;
            size_t inferencesToSkip = config->a2e_inferences_to_skip;  // 0 = every frame

            A2F_LOG_TIMING_SUMMARY("A2E params: bufferLength=%zu, frameRate=%zu/%zu, inferencesToSkip=%zu",
                          bufferLength, frameRateNum, frameRateDen, inferencesToSkip);

            auto classifierParams = ctx->a2eModelInfo->GetExecutorCreationParameters(
                bufferLength,
                frameRateNum,
                frameRateDen,
                inferencesToSkip
            );

            // 4. Create EmotionExecutor
            auto* rawEmotionExecutor = nva2e::CreateClassifierEmotionExecutor(emotionParams, classifierParams);
            if (!rawEmotionExecutor) {
                SetLastError("Failed to create A2E emotion executor");
                return A2F_ERROR_A2E_INIT_FAILED;
            }
            ctx->emotionExecutor = ToUniquePtr(rawEmotionExecutor);

            // 5. Register wrapper emotion callback (forwards to emotionAccumulator and captures timeline for v2 callbacks)
            auto emoCbErr = ctx->emotionExecutor->SetResultsCallback(SdkEmotionResultsCallback, ctx.get());
            if (emoCbErr) {
                SetLastError(emoCbErr);
                return A2F_ERROR_A2E_INIT_FAILED;
            }
        }

        ctx->initialized = true;
        if (g_liveContexts.fetch_add(1) > 0 && nva2x::AreCudaGraphsEnabled()) {
            nva2x::SetCudaGraphsEnabled(false);
            fprintf(stderr, "[A2F] CUDA graphs turned off: more than one context in the process\n");
        }
        *out_context = ctx.release();
        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_context_destroy(A2FContext* context) {
    if (!context) {
        SetLastError("Invalid argument: context is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (context->sessionCount > 0) {
        SetLastError("Cannot destroy context: sessions still active");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    delete context;
    g_liveContexts.fetch_sub(1);
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_get_blendshape_count(
    const A2FContext* context,
    size_t* out_count
) {
    if (!context || !out_count) {
        SetLastError("Invalid argument: context or out_count is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    *out_count = context->weightCount;
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_get_blendshape_name(
    const A2FContext* context,
    size_t index,
    const char** out_name
) {
    if (!context || !out_name) {
        SetLastError("Invalid argument: context or out_name is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (index >= context->blendshapeNames.size()) {
        SetLastError("Index out of bounds");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    *out_name = context->blendshapeNamePtrs[index];
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_get_blendshape_names(
    const A2FContext* context,
    const char*** out_names,
    size_t* out_count
) {
    if (!context || !out_names || !out_count) {
        SetLastError("Invalid argument: NULL pointer");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    *out_names = const_cast<const char**>(context->blendshapeNamePtrs.data());
    *out_count = context->blendshapeNamePtrs.size();
    return A2F_OK;
}

//
// Session Management Functions
//

A2F_API A2FErrorCode a2f_session_create(
    A2FContext* context,
    const A2FSessionConfig* config,
    A2FSession** out_session
) {
    if (!context || !config || !out_session) {
        SetLastError("Invalid argument: NULL pointer");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (!context->initialized) {
        SetLastError("Context not initialized");
        return A2F_ERROR_NOT_INITIALIZED;
    }

    try {
        auto session = std::make_unique<A2FSession>();
        session->context = context;
        session->trackIndex = config->track_index;
        session->frameWeights.reserve(context->weightCount);

        // Set this session as the active session for callback routing
        // Note: SetResultsCallback is already done once in a2f_context_create()
        context->activeSession = session.get();

        context->sessionCount++;
        *out_session = session.release();
        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_set_callback(
    A2FSession* session,
    A2FFrameCallback callback,
    void* user_data
) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(session->mutex);
    session->callback = callback;
    session->userData = user_data;
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_session_set_callback_v2(
    A2FSession* session,
    A2FFrameCallbackV2 callback,
    void* user_data
) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(session->mutex);
    session->callbackV2 = callback;
    session->userDataV2 = user_data;
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_session_set_skin_params(
    A2FSession* session,
    const A2FSkinParams* params
) {
    if (!session || !params) {
        SetLastError("Invalid argument: session or params is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(session->mutex);

    // Copy params to SDK structure (field order matches)
    session->skinParams.lowerFaceSmoothing = params->lower_face_smoothing;
    session->skinParams.upperFaceSmoothing = params->upper_face_smoothing;
    session->skinParams.lowerFaceStrength = params->lower_face_strength;
    session->skinParams.upperFaceStrength = params->upper_face_strength;
    session->skinParams.faceMaskLevel = params->face_mask_level;
    session->skinParams.faceMaskSoftness = params->face_mask_softness;
    session->skinParams.skinStrength = params->skin_strength;
    session->skinParams.blinkStrength = params->blink_strength;
    session->skinParams.eyelidOpenOffset = params->eyelid_open_offset;
    session->skinParams.lipOpenOffset = params->lip_open_offset;
    session->skinParams.blinkOffset = params->blink_offset;

    session->skinParamsSet = true;
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_session_set_tongue_params(
    A2FSession* session,
    float tongue_strength,
    float tongue_height_offset,
    float tongue_depth_offset
) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(session->mutex);
    session->tongueParams.tongueStrength = tongue_strength;
    session->tongueParams.tongueHeightOffset = tongue_height_offset;
    session->tongueParams.tongueDepthOffset = tongue_depth_offset;
    session->tongueParamsSet = true;
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_session_set_emotion_params(
    A2FSession* session,
    const A2FEmotionParams* params
) {
    if (!session || !params) {
        SetLastError("Invalid argument: session or params is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }
    auto* context = session->context;
    if (!context || !context->a2eEnabled || !context->emotionExecutor) {
        return A2F_OK;
    }

    std::lock_guard<std::mutex> lock(session->mutex);
    try {
        nva2e::PostProcessParams pp;
        auto err = nva2e::GetExecutorPostProcessParameters(*context->emotionExecutor, session->trackIndex, pp);
        if (err) {
            SetLastError(err);
            return A2F_ERROR_A2E_EXECUTION_FAILED;
        }
        pp.emotionContrast = params->emotion_contrast;
        pp.maxEmotions = params->max_emotions;
        pp.liveBlendCoef = params->live_blend_coef;
        pp.enablePreferredEmotion = params->enable_preferred_emotion != 0;
        pp.preferredEmotionStrength = params->preferred_emotion_strength;
        pp.emotionStrength = params->emotion_strength;
        // The SDK keeps a view: the values must outlive this call and this session, so they live on the context.
        std::vector<float>& preferred = context->preferredEmotionByTrack[session->trackIndex];
        preferred.assign(params->preferred_emotion, params->preferred_emotion + 10);
        pp.preferredEmotion = nva2x::HostTensorFloatConstView{preferred.data(), preferred.size()};
        session->preferredEmotionSet = pp.enablePreferredEmotion;
        err = nva2e::SetExecutorPostProcessParameters(*context->emotionExecutor, session->trackIndex, pp);
        if (err) {
            SetLastError(err);
            return A2F_ERROR_A2E_EXECUTION_FAILED;
        }
        return A2F_OK;
    } catch (const std::exception& e) {
        SetLastError(e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_push_audio(
    A2FSession* session,
    const float* samples,
    size_t sample_count
) {
    if (!session || !samples) {
        SetLastError("Invalid argument: NULL pointer");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (session->audioFinalized) {
        SetLastError("Session already finalized");
        return A2F_ERROR_SESSION_CLOSED;
    }

    auto* context = session->context;
    if (!context || !context->bundle) {
        SetLastError("Context not available");
        return A2F_ERROR_NOT_INITIALIZED;
    }

    try {
        // Note: Emotion accumulator initialization moved to a2f_session_finalize()
        // A2E executor will populate emotions from audio, or neutral fallback will be used

        // Accumulate audio
        auto& audioAccumulator = context->bundle->GetAudioAccumulator(session->trackIndex);
        auto err = audioAccumulator.Accumulate(
            nva2x::HostTensorFloatConstView{samples, sample_count},
            context->bundle->GetCudaStream().Data()
        );
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        // Track total samples for emotion timestamp sync
        session->totalSamplesPushed += sample_count;

        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_push_audio_int16(
    A2FSession* session,
    const int16_t* samples,
    size_t sample_count
) {
    if (!session || !samples) {
        SetLastError("Invalid argument: NULL pointer");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    // Convert int16 to float32
    std::vector<float> floatSamples(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        floatSamples[i] = static_cast<float>(samples[i]) / 32768.0f;
    }

    return a2f_session_push_audio(session, floatSamples.data(), sample_count);
}

A2F_API A2FErrorCode a2f_session_execute(
    A2FSession* session,
    size_t* out_pending_frames
) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    auto* context = session->context;
    if (!context || !context->bundle) {
        SetLastError("Context not available");
        return A2F_ERROR_NOT_INITIALIZED;
    }

    try {
        using Clock = std::chrono::high_resolution_clock;

        auto& executor = context->bundle->GetExecutor();

        // Apply skin params if set (only once, before first execution)
        if (session->skinParamsSet) {
            auto err = nva2f::SetExecutorSkinParameters(executor, session->trackIndex, session->skinParams);
            if (err) {
                SetLastError(err);
                return A2F_ERROR_EXECUTION_FAILED;
            }
            session->skinParamsSet = false;  // Only apply once
        }
        if (session->tongueParamsSet) {
            auto err = nva2f::SetExecutorTongueParameters(executor, session->trackIndex, session->tongueParams);
            if (err) {
                SetLastError(err);
                return A2F_ERROR_EXECUTION_FAILED;
            }
            session->tongueParamsSet = false;
        }

        // Low Latency Streaming Pattern (from NVIDIA SDK sample-a2f-a2e-executor)
        // Priority: A2F first, then A2E only when needed to unblock A2F
        // This minimizes TTFB by producing frames as soon as possible
        int a2fExecCount = 0;
        int a2eExecCount = 0;
        auto loopStart = Clock::now();

        while (true) {
            // 1. Try A2F first - this is the output we want
            size_t a2fReadyTracks = nva2x::GetNbReadyTracks(executor);
            if (a2fReadyTracks > 0) {
                auto a2fStart = Clock::now();
                auto err = executor.Execute(nullptr);
                auto a2fEnd = Clock::now();
                auto a2fMs = std::chrono::duration<double, std::milli>(a2fEnd - a2fStart).count();
                A2F_LOG_TIMING("A2F execute: %.2fms (ready tracks: %zu)", a2fMs, a2fReadyTracks);

                if (err) {
                    SetLastError(err);
                    return A2F_ERROR_EXECUTION_FAILED;
                }
                a2fExecCount++;
                continue;  // Check if more A2F can be done
            }

            // 2. A2F blocked - try A2E to unblock it
            if (context->a2eEnabled && context->emotionExecutor) {
                size_t a2eReadyTracks = nva2x::GetNbReadyTracks(*context->emotionExecutor);
                if (a2eReadyTracks > 0) {
                    auto a2eStart = Clock::now();
                    auto err = context->emotionExecutor->Execute(nullptr);
                    auto a2eEnd = Clock::now();
                    auto a2eMs = std::chrono::duration<double, std::milli>(a2eEnd - a2eStart).count();
                    A2F_LOG_TIMING("A2E execute: %.2fms (ready tracks: %zu)", a2eMs, a2eReadyTracks);

                    if (err) {
                        SetLastError(err);
                        return A2F_ERROR_A2E_EXECUTION_FAILED;
                    }
                    a2eExecCount++;
                    continue;  // A2E might have unblocked A2F, check again
                }
            } else if (!context->a2eEnabled) {
                // A2E disabled: feed neutral emotion to unblock A2F
                auto& emotionAccumulator = context->bundle->GetEmotionAccumulator(session->trackIndex);
                std::vector<float> neutralEmotion(emotionAccumulator.GetEmotionSize(), 0.0f);
                auto err = emotionAccumulator.Accumulate(
                    static_cast<int64_t>(session->totalSamplesPushed.load()),
                    nva2x::HostTensorFloatConstView{neutralEmotion.data(), neutralEmotion.size()},
                    context->bundle->GetCudaStream().Data()
                );
                if (err) {
                    SetLastError(err);
                    return A2F_ERROR_EXECUTION_FAILED;
                }
                session->neutralEmotionAccumulated = true;
                // Don't continue here - neutral emotion is instant, no need to loop
            }

            // 3. Neither A2F nor A2E can run - exit loop
            break;
        }

        auto loopEnd = Clock::now();
        auto loopMs = std::chrono::duration<double, std::milli>(loopEnd - loopStart).count();
        if (a2fExecCount > 0 || a2eExecCount > 0) {
            A2F_LOG_TIMING("Execute loop: A2F %d calls, A2E %d calls, total %.2fms",
                          a2fExecCount, a2eExecCount, loopMs);
        }

        // Return current ready state
        if (out_pending_frames) {
            *out_pending_frames = nva2x::GetNbReadyTracks(executor);
        }

        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_wait(A2FSession* session) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }
    auto* context = session->context;
    if (!context || !context->bundle) {
        SetLastError("Context not available");
        return A2F_ERROR_NOT_INITIALIZED;
    }
    try {
        // The CPU blendshape solve finishes on the SDK job runner; this returns once every frame callback has run.
        auto err = context->bundle->GetExecutor().Wait(session->trackIndex);
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }
        return A2F_OK;
    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_finalize(A2FSession* session) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    if (session->audioFinalized) {
        return A2F_OK;  // Already finalized
    }

    auto* context = session->context;
    if (!context || !context->bundle) {
        SetLastError("Context not available");
        return A2F_ERROR_NOT_INITIALIZED;
    }

    try {
        using Clock = std::chrono::high_resolution_clock;
        auto finalizeStart = Clock::now();
        double totalA2eMs = 0.0;
        double totalA2fMs = 0.0;
        int a2eExecCount = 0;
        int a2fExecCount = 0;

        // 1. Close audio accumulator
        auto& audioAccumulator = context->bundle->GetAudioAccumulator(session->trackIndex);
        auto err = audioAccumulator.Close();
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        session->audioFinalized = true;

        auto& executor = context->bundle->GetExecutor();
        auto& emotionAccumulator = context->bundle->GetEmotionAccumulator(session->trackIndex);

        // 2. Process loop: A2E → close emotion accumulator when done → A2F
        while (true) {
            // Process A2E (Audio2Emotion)
            if (context->a2eEnabled && context->emotionExecutor) {
                while (nva2x::GetNbReadyTracks(*context->emotionExecutor) > 0) {
                    auto a2eStart = Clock::now();
                    err = context->emotionExecutor->Execute(nullptr);
                    auto a2eEnd = Clock::now();
                    totalA2eMs += std::chrono::duration<double, std::milli>(a2eEnd - a2eStart).count();
                    a2eExecCount++;
                    if (err) {
                        SetLastError(err);
                        return A2F_ERROR_A2E_EXECUTION_FAILED;
                    }
                }

                // Check if A2E is complete - close emotion accumulator
                if (!session->emotionAccumulatorClosed &&
                    context->emotionExecutor->GetNbAvailableExecutions(session->trackIndex) == 0) {
                    err = emotionAccumulator.Close();
                    if (err) {
                        SetLastError(err);
                        return A2F_ERROR_EXECUTION_FAILED;
                    }
                    session->emotionAccumulatorClosed = true;
                }
            } else if (!session->emotionAccumulatorClosed) {
                // A2E disabled: handle emotion accumulator
                if (!session->neutralEmotionAccumulated) {
                    // Batch mode: no execute() was called, need to add neutral emotion
                    std::vector<float> neutralEmotion(emotionAccumulator.GetEmotionSize(), 0.0f);
                    err = emotionAccumulator.Accumulate(
                        static_cast<int64_t>(session->totalSamplesPushed.load()),
                        nva2x::HostTensorFloatConstView{neutralEmotion.data(), neutralEmotion.size()},
                        context->bundle->GetCudaStream().Data()
                    );
                    if (err) {
                        SetLastError(err);
                        return A2F_ERROR_EXECUTION_FAILED;
                    }
                }
                // Close the accumulator (streaming mode already has emotions from execute())
                err = emotionAccumulator.Close();
                if (err) {
                    SetLastError(err);
                    return A2F_ERROR_EXECUTION_FAILED;
                }
                session->emotionAccumulatorClosed = true;
            }

            // Process A2F (Audio2Face)
            if (nva2x::GetNbReadyTracks(executor) > 0) {
                auto a2fStart = Clock::now();
                err = executor.Execute(nullptr);
                auto a2fEnd = Clock::now();
                totalA2fMs += std::chrono::duration<double, std::milli>(a2fEnd - a2fStart).count();
                a2fExecCount++;
                if (err) {
                    SetLastError(err);
                    return A2F_ERROR_EXECUTION_FAILED;
                }
                continue;
            }

            break;
        }

        // Wait for async work to complete
        auto waitStart = Clock::now();
        err = executor.Wait(session->trackIndex);
        auto waitEnd = Clock::now();
        auto waitMs = std::chrono::duration<double, std::milli>(waitEnd - waitStart).count();

        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        auto finalizeEnd = Clock::now();
        auto totalMs = std::chrono::duration<double, std::milli>(finalizeEnd - finalizeStart).count();

        A2F_LOG_TIMING_SUMMARY("Finalize summary: A2E %.2fms (%d calls), A2F %.2fms (%d calls), Wait %.2fms, Total %.2fms",
            totalA2eMs, a2eExecCount, totalA2fMs, a2fExecCount, waitMs, totalMs);

        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_reset(A2FSession* session) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    auto* context = session->context;
    if (!context || !context->bundle) {
        SetLastError("Context not available");
        return A2F_ERROR_NOT_INITIALIZED;
    }

    try {
        // Reset audio accumulator
        auto& audioAccumulator = context->bundle->GetAudioAccumulator(session->trackIndex);
        auto err = audioAccumulator.Reset();
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        // Reset emotion accumulator
        auto& emotionAccumulator = context->bundle->GetEmotionAccumulator(session->trackIndex);
        err = emotionAccumulator.Reset();
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        // Reset executor track
        auto& executor = context->bundle->GetExecutor();
        err = executor.Reset(session->trackIndex);
        if (err) {
            SetLastError(err);
            return A2F_ERROR_EXECUTION_FAILED;
        }

        // Reset emotion executor if A2E is enabled
        if (context->a2eEnabled && context->emotionExecutor) {
            err = context->emotionExecutor->Reset(session->trackIndex);
            if (err) {
                SetLastError(err);
                return A2F_ERROR_EXECUTION_FAILED;
            }
        }

        session->audioFinalized = false;
        session->emotionInitialized = false;
        session->emotionAccumulatorClosed = false;
        session->skinParamsSet = false;
        session->tongueParamsSet = false;
        session->totalSamplesPushed = 0;
        session->neutralEmotionAccumulated = false;
        session->frameWeights.clear();
        session->frameEmotions.clear();
        {
            std::lock_guard<std::mutex> lock(session->emotionTimelineMutex);
            session->emotionTimeline.clear();
        }

        return A2F_OK;

    } catch (const std::exception& e) {
        SetLastError(std::string("Exception: ") + e.what());
        return A2F_ERROR_UNKNOWN;
    }
}

A2F_API A2FErrorCode a2f_session_destroy(A2FSession* session) {
    if (!session) {
        SetLastError("Invalid argument: session is NULL");
        return A2F_ERROR_INVALID_ARGUMENT;
    }

    auto* context = session->context;
    if (context) {
        // Reset accumulators and executor track for the next session
        if (context->bundle) {
            try {
                // Let in-flight frame callbacks finish: they read this session (callback, frame buffer).
                context->bundle->GetExecutor().Wait(session->trackIndex);

                // Reset audio accumulator
                auto& audioAccumulator = context->bundle->GetAudioAccumulator(session->trackIndex);
                audioAccumulator.Reset();

                // Reset emotion accumulator
                auto& emotionAccumulator = context->bundle->GetEmotionAccumulator(session->trackIndex);
                emotionAccumulator.Reset();

                // Reset executor track
                auto& executor = context->bundle->GetExecutor();
                executor.Reset(session->trackIndex);

                // Reset emotion executor if A2E is enabled
                if (context->a2eEnabled && context->emotionExecutor) {
                    context->emotionExecutor->Reset(session->trackIndex);
                }

                // Do not carry this session's preferred emotion into the next session on the track. The A2E executor
                // accepts parameter changes only before execution starts, so this goes after the track reset.
                if (session->preferredEmotionSet && context->a2eEnabled && context->emotionExecutor) {
                    nva2e::PostProcessParams pp;
                    if (!nva2e::GetExecutorPostProcessParameters(*context->emotionExecutor, session->trackIndex, pp)) {
                        pp.enablePreferredEmotion = false;
                        nva2e::SetExecutorPostProcessParameters(*context->emotionExecutor, session->trackIndex, pp);
                    }
                }
            } catch (...) {
                // Ignore errors during cleanup
            }
        }

        // Clear activeSession if this session is the active one
        if (context->activeSession == session) {
            context->activeSession = nullptr;
        }
        context->sessionCount--;
    }

    delete session;
    return A2F_OK;
}

//
// Utility Functions
//

A2F_API const char* a2f_get_last_error_message(void) {
    return g_lastErrorMessage.c_str();
}

A2F_API A2FErrorCode a2f_set_gpu_blendshape_solver(int enable) {
    g_useGpuBlendshapeSolver.store(enable != 0);
    return A2F_OK;
}

A2F_API A2FErrorCode a2f_set_cuda_graphs(int enable) {
    if (enable != 0 && g_liveContexts.load() > 1) {
        SetLastError("Cannot turn CUDA graphs on: more than one context is alive");
        return A2F_ERROR_INVALID_ARGUMENT;
    }
    nva2x::SetCudaGraphsEnabled(enable != 0);
    return A2F_OK;
}

A2F_API const char* a2f_get_version(void) {
    return A2F_VERSION;
}

} // extern "C"
