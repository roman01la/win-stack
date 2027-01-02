/*
 * nvoptix_unix.h — Clean-room shared Wine PE <-> macOS Unix-callout ABI
 *                  for nvoptix.dll / nvoptix.so (OptiX ABI 87).
 *
 * Uses strictly fixed-width integer/pointer types (<stdint.h> / <stddef.h>) so
 * MinGW Win64 (nvoptix.dll) and macOS x86_64 (nvoptix.so) share byte-identical
 * struct layouts across Wine's __wine_unix_call_dispatcher boundary.
 */

#ifndef NVOPTIX_UNIX_H
#define NVOPTIX_UNIX_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define NVOPTIX_CALL __stdcall
#else
#define NVOPTIX_CALL
#endif

#define NVOPTIX_ABI_VERSION 87
#define NVOPTIX_UNIX_MAGIC  0x4e564f58u /* "NVOX" */

/* Clean-room OptiX status codes */
typedef int32_t OptixResult;

#define OPTIX_SUCCESS                                  0
#define OPTIX_ERROR_INVALID_VALUE                   7001
#define OPTIX_ERROR_HOST_OUT_OF_MEMORY              7002
#define OPTIX_ERROR_INVALID_OPERATION               7003
#define OPTIX_ERROR_FILE_IO_ERROR                   7004
#define OPTIX_ERROR_INVALID_FILE_FORMAT             7005
#define OPTIX_ERROR_DISK_CACHE_INVALID_PATH         7010
#define OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR     7011
#define OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR       7012
#define OPTIX_ERROR_DISK_CACHE_INVALID_DATA         7013
#define OPTIX_ERROR_LAUNCH_FAILURE                  7050
#define OPTIX_ERROR_INVALID_DEVICE_CONTEXT          7051
#define OPTIX_ERROR_CUDA_NOT_INITIALIZED            7052
#define OPTIX_ERROR_VALIDATION_FAILURE              7053
#define OPTIX_ERROR_INVALID_INPUT                   7200
#define OPTIX_ERROR_INVALID_LAUNCH_PARAMETER        7201
#define OPTIX_ERROR_INVALID_PAYLOAD_ACCESS          7202
#define OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS        7203
#define OPTIX_ERROR_INVALID_FUNCTION_USE            7204
#define OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS      7205
#define OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY 7250
#define OPTIX_ERROR_PIPELINE_LINK_ERROR             7251
#define OPTIX_ERROR_ILLEGAL_DURING_TASK_EXECUTE     7270
#define OPTIX_ERROR_INTERNAL_COMPILER_ERROR         7299
#define OPTIX_ERROR_DENOISER_MODEL_NOT_SET          7300
#define OPTIX_ERROR_DENOISER_NOT_INITIALIZED        7301
#define OPTIX_ERROR_NOT_COMPATIBLE                  7400
#define OPTIX_ERROR_PAYLOAD_TYPE_MISMATCH           7500
#define OPTIX_ERROR_PAYLOAD_TYPE_RESOLUTION_FAILED  7501
#define OPTIX_ERROR_PAYLOAD_TYPE_ID_INVALID         7502
#define OPTIX_ERROR_NOT_SUPPORTED                   7800
#define OPTIX_ERROR_UNSUPPORTED_ABI_VERSION         7801
#define OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH    7802
#define OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS  7803
#define OPTIX_ERROR_LIBRARY_NOT_FOUND               7804
#define OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND          7805
#define OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE          7806
#define OPTIX_ERROR_DEVICE_OUT_OF_MEMORY            7807
#define OPTIX_ERROR_CUDA_ERROR                      7900
#define OPTIX_ERROR_INTERNAL_ERROR                  7990
#define OPTIX_ERROR_UNKNOWN                         7999

/* Opaque CUDA / OptiX handles */
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUstream;

typedef struct OptixDeviceContext_t *OptixDeviceContext;
typedef struct OptixModule_t        *OptixModule;
typedef struct OptixProgramGroup_t  *OptixProgramGroup;
typedef struct OptixPipeline_t      *OptixPipeline;
typedef struct OptixDenoiser_t      *OptixDenoiser;
typedef struct OptixTask_t          *OptixTask;
typedef uint64_t                     OptixTraversableHandle;
typedef uint32_t                     OptixVisibilityMask;

typedef void (NVOPTIX_CALL *OptixLogCallback)(
    uint32_t level, const char *tag, const char *message, void *cbdata);

/* ---- Clean-room ABI 87 fixed-width structs ---- */

typedef struct OptixDeviceContextOptions {
    OptixLogCallback logCallbackFunction;
    void            *logCallbackData;
    int32_t          logCallbackLevel;
    uint32_t         validationMode;
} OptixDeviceContextOptions;

typedef struct OptixModuleCompileBoundValueEntry {
    size_t      pipelineParamOffsetInBytes;
    size_t      sizeInBytes;
    const void *boundValuePtr;
    const char *annotation;
} OptixModuleCompileBoundValueEntry;

typedef struct OptixPayloadType {
    uint32_t        numPayloadValues;
    const uint32_t *payloadSemantics;
} OptixPayloadType;

typedef struct OptixModuleCompileOptions {
    int32_t                                   maxRegisterCount;
    int32_t                                   optLevel;
    int32_t                                   debugLevel;
    const OptixModuleCompileBoundValueEntry  *boundValues;
    uint32_t                                  numBoundValues;
    uint32_t                                  numPayloadTypes;
    const OptixPayloadType                   *payloadTypes;
} OptixModuleCompileOptions;

typedef struct OptixPipelineCompileOptions {
    int32_t     usesMotionBlur;
    uint32_t    traversableGraphFlags;
    int32_t     numPayloadValues;
    int32_t     numAttributeValues;
    uint32_t    exceptionFlags;
    const char *pipelineLaunchParamsVariableName;
    uint32_t    usesPrimitiveTypeFlags;
    int32_t     allowOpacityMicromaps;
} OptixPipelineCompileOptions;

typedef struct OptixPipelineLinkOptions {
    uint32_t maxTraceDepth;
} OptixPipelineLinkOptions;

typedef struct OptixBuiltinISOptions {
    int32_t  builtinISModuleType;
    int32_t  usesMotionBlur;
    uint32_t buildFlags;
    uint32_t curveEndcapFlags;
} OptixBuiltinISOptions;

typedef struct OptixProgramGroupSingleModule {
    OptixModule module;
    const char *entryFunctionName;
} OptixProgramGroupSingleModule;

typedef struct OptixProgramGroupHitgroup {
    OptixModule moduleCH;
    const char *entryFunctionNameCH;
    OptixModule moduleAH;
    const char *entryFunctionNameAH;
    OptixModule moduleIS;
    const char *entryFunctionNameIS;
} OptixProgramGroupHitgroup;

typedef struct OptixProgramGroupCallables {
    OptixModule moduleDC;
    const char *entryFunctionNameDC;
    OptixModule moduleCC;
    const char *entryFunctionNameCC;
} OptixProgramGroupCallables;

typedef struct OptixProgramGroupDesc {
    int32_t  kind;
    uint32_t flags;
    union {
        OptixProgramGroupSingleModule raygen;
        OptixProgramGroupSingleModule miss;
        OptixProgramGroupSingleModule exception;
        OptixProgramGroupCallables    callables;
        OptixProgramGroupHitgroup     hitgroup;
    };
} OptixProgramGroupDesc;

typedef struct OptixProgramGroupOptions {
    const OptixPayloadType *payloadType;
} OptixProgramGroupOptions;

typedef struct OptixStackSizes {
    uint32_t cssRG;
    uint32_t cssMS;
    uint32_t cssCH;
    uint32_t cssAH;
    uint32_t cssIS;
    uint32_t cssCC;
    uint32_t dssDC;
} OptixStackSizes;

typedef struct OptixMotionOptions {
    uint16_t numKeys;
    uint16_t flags;
    float    timeBegin;
    float    timeEnd;
} OptixMotionOptions;

typedef struct OptixAccelBuildOptions {
    uint32_t           buildFlags;
    int32_t            operation;
    OptixMotionOptions motionOptions;
} OptixAccelBuildOptions;

typedef struct OptixAccelBufferSizes {
    size_t outputSizeInBytes;
    size_t tempSizeInBytes;
    size_t tempUpdateSizeInBytes;
} OptixAccelBufferSizes;

typedef struct OptixAccelEmitDesc {
    CUdeviceptr result;
    int32_t     type;
} OptixAccelEmitDesc;

typedef struct OptixRelocationInfo {
    uint64_t info[4];
} OptixRelocationInfo;

typedef struct OptixOpacityMicromapDesc {
    uint32_t byteOffset;
    uint16_t subdivisionLevel;
    uint16_t format;
} OptixOpacityMicromapDesc;

typedef struct OptixOpacityMicromapHistogramEntry {
    uint32_t count;
    uint32_t subdivisionLevel;
    int32_t  format;
} OptixOpacityMicromapHistogramEntry;

typedef struct OptixOpacityMicromapUsageCount {
    uint32_t count;
    uint32_t subdivisionLevel;
    int32_t  format;
} OptixOpacityMicromapUsageCount;

typedef struct OptixBuildInputOpacityMicromap {
    int32_t                               indexingMode;
    CUdeviceptr                           opacityMicromapArray;
    CUdeviceptr                           indexBuffer;
    uint32_t                              indexSizeInBytes;
    uint32_t                              indexStrideInBytes;
    uint32_t                              indexOffset;
    uint32_t                              numMicromapUsageCounts;
    const OptixOpacityMicromapUsageCount *micromapUsageCounts;
} OptixBuildInputOpacityMicromap;

typedef struct OptixRelocateInputOpacityMicromap {
    CUdeviceptr opacityMicromapArray;
} OptixRelocateInputOpacityMicromap;

typedef struct OptixOpacityMicromapArrayBuildInput {
    uint32_t                                  flags;
    CUdeviceptr                               inputBuffer;
    CUdeviceptr                               perMicromapDescBuffer;
    uint32_t                                  perMicromapDescStrideInBytes;
    uint32_t                                  numMicromapHistogramEntries;
    const OptixOpacityMicromapHistogramEntry *micromapHistogramEntries;
} OptixOpacityMicromapArrayBuildInput;

typedef struct OptixDisplacementMicromapDesc {
    uint32_t byteOffset;
    uint16_t subdivisionLevel;
    uint16_t format;
} OptixDisplacementMicromapDesc;

typedef struct OptixDisplacementMicromapHistogramEntry {
    uint32_t count;
    uint32_t subdivisionLevel;
    int32_t  format;
} OptixDisplacementMicromapHistogramEntry;

typedef struct OptixDisplacementMicromapUsageCount {
    uint32_t count;
    uint32_t subdivisionLevel;
    int32_t  format;
} OptixDisplacementMicromapUsageCount;

typedef struct OptixDisplacementMicromapArrayBuildInput {
    int32_t                                        flags;
    CUdeviceptr                                    displacementValuesBuffer;
    CUdeviceptr                                    perDisplacementMicromapDescBuffer;
    uint32_t                                       perDisplacementMicromapDescStrideInBytes;
    uint32_t                                       numDisplacementMicromapHistogramEntries;
    const OptixDisplacementMicromapHistogramEntry *displacementMicromapHistogramEntries;
} OptixDisplacementMicromapArrayBuildInput;

typedef struct OptixBuildInputDisplacementMicromap {
    int32_t                                    indexingMode;
    CUdeviceptr                                displacementMicromapArray;
    CUdeviceptr                                displacementMicromapIndexBuffer;
    CUdeviceptr                                vertexDirectionsBuffer;
    CUdeviceptr                                vertexBiasAndScaleBuffer;
    CUdeviceptr                                triangleFlagsBuffer;
    uint32_t                                   displacementMicromapIndexOffset;
    uint32_t                                   displacementMicromapIndexStrideInBytes;
    uint32_t                                   displacementMicromapIndexSizeInBytes;
    int32_t                                    vertexDirectionFormat;
    uint32_t                                   vertexDirectionStrideInBytes;
    int32_t                                    vertexBiasAndScaleFormat;
    uint32_t                                   vertexBiasAndScaleStrideInBytes;
    uint32_t                                   triangleFlagsStrideInBytes;
    uint32_t                                   numDisplacementMicromapUsageCounts;
    const OptixDisplacementMicromapUsageCount *displacementMicromapUsageCounts;
} OptixBuildInputDisplacementMicromap;

typedef struct OptixMicromapBufferSizes {
    size_t outputSizeInBytes;
    size_t tempSizeInBytes;
} OptixMicromapBufferSizes;

typedef struct OptixMicromapBuffers {
    CUdeviceptr output;
    size_t      outputSizeInBytes;
    CUdeviceptr temp;
    size_t      tempSizeInBytes;
} OptixMicromapBuffers;

typedef struct OptixBuildInputTriangleArray {
    const CUdeviceptr                  *vertexBuffers;
    uint32_t                            numVertices;
    int32_t                             vertexFormat;
    uint32_t                            vertexStrideInBytes;
    CUdeviceptr                         indexBuffer;
    uint32_t                            numIndexTriplets;
    int32_t                             indexFormat;
    uint32_t                            indexStrideInBytes;
    CUdeviceptr                         preTransform;
    const uint32_t                     *flags;
    uint32_t                            numSbtRecords;
    CUdeviceptr                         sbtIndexOffsetBuffer;
    uint32_t                            sbtIndexOffsetSizeInBytes;
    uint32_t                            sbtIndexOffsetStrideInBytes;
    uint32_t                            primitiveIndexOffset;
    int32_t                             transformFormat;
    OptixBuildInputOpacityMicromap      opacityMicromap;
    OptixBuildInputDisplacementMicromap displacementMicromap;
} OptixBuildInputTriangleArray;

typedef struct OptixBuildInputCurveArray {
    int32_t            curveType;
    uint32_t           numPrimitives;
    const CUdeviceptr *vertexBuffers;
    uint32_t           numVertices;
    uint32_t           vertexStrideInBytes;
    const CUdeviceptr *widthBuffers;
    uint32_t           widthStrideInBytes;
    const CUdeviceptr *normalBuffers;
    uint32_t           normalStrideInBytes;
    CUdeviceptr        indexBuffer;
    uint32_t           indexStrideInBytes;
    uint32_t           flag;
    uint32_t           primitiveIndexOffset;
    uint32_t           endcapFlags;
} OptixBuildInputCurveArray;

typedef struct OptixBuildInputSphereArray {
    const CUdeviceptr *vertexBuffers;
    uint32_t           vertexStrideInBytes;
    uint32_t           numVertices;
    const CUdeviceptr *radiusBuffers;
    uint32_t           radiusStrideInBytes;
    int32_t            singleRadius;
    const uint32_t    *flags;
    uint32_t           numSbtRecords;
    CUdeviceptr        sbtIndexOffsetBuffer;
    uint32_t           sbtIndexOffsetSizeInBytes;
    uint32_t           sbtIndexOffsetStrideInBytes;
    uint32_t           primitiveIndexOffset;
} OptixBuildInputSphereArray;

typedef struct OptixAabb {
    float minX, minY, minZ;
    float maxX, maxY, maxZ;
} OptixAabb;

typedef struct OptixBuildInputCustomPrimitiveArray {
    const CUdeviceptr *aabbBuffers;
    uint32_t           numPrimitives;
    uint32_t           strideInBytes;
    const uint32_t    *flags;
    uint32_t           numSbtRecords;
    CUdeviceptr        sbtIndexOffsetBuffer;
    uint32_t           sbtIndexOffsetSizeInBytes;
    uint32_t           sbtIndexOffsetStrideInBytes;
    uint32_t           primitiveIndexOffset;
} OptixBuildInputCustomPrimitiveArray;

typedef struct OptixBuildInputInstanceArray {
    CUdeviceptr instances;
    uint32_t    numInstances;
    uint32_t    instanceStride;
} OptixBuildInputInstanceArray;

typedef struct OptixBuildInput {
    int32_t type;
    union {
        OptixBuildInputTriangleArray        triangleArray;
        OptixBuildInputCurveArray           curveArray;
        OptixBuildInputSphereArray          sphereArray;
        OptixBuildInputCustomPrimitiveArray customPrimitiveArray;
        OptixBuildInputInstanceArray        instanceArray;
        char                                pad[1024];
    };
} OptixBuildInput;

typedef struct OptixRelocateInputInstanceArray {
    uint32_t    numInstances;
    CUdeviceptr traversableHandles;
} OptixRelocateInputInstanceArray;

typedef struct OptixRelocateInputTriangleArray {
    uint32_t                          numSbtRecords;
    OptixRelocateInputOpacityMicromap opacityMicromap;
} OptixRelocateInputTriangleArray;

typedef struct OptixRelocateInput {
    int32_t type;
    union {
        OptixRelocateInputInstanceArray instanceArray;
        OptixRelocateInputTriangleArray triangleArray;
    };
} OptixRelocateInput;

typedef struct OptixInstance {
    float                  transform[12];
    uint32_t               instanceId;
    uint32_t               sbtOffset;
    uint32_t               visibilityMask;
    uint32_t               flags;
    OptixTraversableHandle traversableHandle;
    uint32_t               pad[2];
} OptixInstance;

typedef struct OptixShaderBindingTable {
    CUdeviceptr raygenRecord;
    CUdeviceptr exceptionRecord;
    CUdeviceptr missRecordBase;
    uint32_t    missRecordStrideInBytes;
    uint32_t    missRecordCount;
    CUdeviceptr hitgroupRecordBase;
    uint32_t    hitgroupRecordStrideInBytes;
    uint32_t    hitgroupRecordCount;
    CUdeviceptr callablesRecordBase;
    uint32_t    callablesRecordStrideInBytes;
    uint32_t    callablesRecordCount;
} OptixShaderBindingTable;

typedef struct OptixImage2D {
    CUdeviceptr data;
    uint32_t    width;
    uint32_t    height;
    uint32_t    rowStrideInBytes;
    uint32_t    pixelStrideInBytes;
    int32_t     format;
} OptixImage2D;

typedef struct OptixDenoiserOptions {
    uint32_t guideAlbedo;
    uint32_t guideNormal;
    int32_t  denoiseAlpha;
} OptixDenoiserOptions;

typedef struct OptixDenoiserGuideLayer {
    OptixImage2D albedo;
    OptixImage2D normal;
    OptixImage2D flow;
    OptixImage2D previousOutputInternalGuideLayer;
    OptixImage2D outputInternalGuideLayer;
    OptixImage2D flowTrustworthiness;
} OptixDenoiserGuideLayer;

typedef struct OptixDenoiserLayer {
    OptixImage2D input;
    OptixImage2D previousOutput;
    OptixImage2D output;
    int32_t      type;
} OptixDenoiserLayer;

typedef struct OptixDenoiserParams {
    CUdeviceptr hdrIntensity;
    float       blendFactor;
    CUdeviceptr hdrAverageColor;
    uint32_t    temporalModeUsePreviousLayers;
} OptixDenoiserParams;

typedef struct OptixDenoiserSizes {
    size_t   stateSizeInBytes;
    size_t   withOverlapScratchSizeInBytes;
    size_t   withoutOverlapScratchSizeInBytes;
    uint32_t overlapWindowSizeInPixels;
    size_t   computeAverageColorSizeInBytes;
    size_t   computeIntensitySizeInBytes;
    size_t   internalGuideLayerPixelSizeInBytes;
} OptixDenoiserSizes;

/* Clean-room OptiX ABI 87 48-entry dispatch table */
typedef struct OptixFunctionTable {
    /* 0..1: Error strings */
    const char *(NVOPTIX_CALL *optixGetErrorName)(OptixResult result);
    const char *(NVOPTIX_CALL *optixGetErrorString)(OptixResult result);

    /* 2..11: Device context */
    OptixResult (NVOPTIX_CALL *optixDeviceContextCreate)(
        CUcontext fromContext, const OptixDeviceContextOptions *options, OptixDeviceContext *context);
    OptixResult (NVOPTIX_CALL *optixDeviceContextDestroy)(OptixDeviceContext context);
    OptixResult (NVOPTIX_CALL *optixDeviceContextGetProperty)(
        OptixDeviceContext context, int32_t property, void *value, size_t sizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDeviceContextSetLogCallback)(
        OptixDeviceContext context, OptixLogCallback callbackFunction, void *callbackData, uint32_t callbackLevel);
    OptixResult (NVOPTIX_CALL *optixDeviceContextSetCacheEnabled)(OptixDeviceContext context, int32_t enabled);
    OptixResult (NVOPTIX_CALL *optixDeviceContextSetCacheLocation)(OptixDeviceContext context, const char *location);
    OptixResult (NVOPTIX_CALL *optixDeviceContextSetCacheDatabaseSizes)(
        OptixDeviceContext context, size_t lowWaterMark, size_t highWaterMark);
    OptixResult (NVOPTIX_CALL *optixDeviceContextGetCacheEnabled)(OptixDeviceContext context, int32_t *enabled);
    OptixResult (NVOPTIX_CALL *optixDeviceContextGetCacheLocation)(
        OptixDeviceContext context, char *location, size_t locationSize);
    OptixResult (NVOPTIX_CALL *optixDeviceContextGetCacheDatabaseSizes)(
        OptixDeviceContext context, size_t *lowWaterMark, size_t *highWaterMark);

    /* 12..16: Modules */
    OptixResult (NVOPTIX_CALL *optixModuleCreate)(
        OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
        const OptixPipelineCompileOptions *pipelineCompileOptions, const char *input, size_t inputSize,
        char *logString, size_t *logStringSize, OptixModule *module);
    OptixResult (NVOPTIX_CALL *optixModuleCreateWithTasks)(
        OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
        const OptixPipelineCompileOptions *pipelineCompileOptions, const char *input, size_t inputSize,
        char *logString, size_t *logStringSize, OptixModule *module, OptixTask *firstTask);
    OptixResult (NVOPTIX_CALL *optixModuleGetCompilationState)(OptixModule module, int32_t *state);
    OptixResult (NVOPTIX_CALL *optixModuleDestroy)(OptixModule module);
    OptixResult (NVOPTIX_CALL *optixBuiltinISModuleGet)(
        OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
        const OptixPipelineCompileOptions *pipelineCompileOptions, const OptixBuiltinISOptions *builtinISOptions,
        OptixModule *builtinModule);

    /* 17: Tasks */
    OptixResult (NVOPTIX_CALL *optixTaskExecute)(
        OptixTask task, OptixTask *additionalTasks, uint32_t maxNumAdditionalTasks,
        uint32_t *numAdditionalTasksCreated);

    /* 18..20: Program groups */
    OptixResult (NVOPTIX_CALL *optixProgramGroupCreate)(
        OptixDeviceContext context, const OptixProgramGroupDesc *programDescriptions, uint32_t numProgramGroups,
        const OptixProgramGroupOptions *options, char *logString, size_t *logStringSize,
        OptixProgramGroup *programGroups);
    OptixResult (NVOPTIX_CALL *optixProgramGroupDestroy)(OptixProgramGroup programGroup);
    OptixResult (NVOPTIX_CALL *optixProgramGroupGetStackSize)(
        OptixProgramGroup programGroup, OptixStackSizes *stackSizes, OptixPipeline pipeline);

    /* 21..23: Pipelines */
    OptixResult (NVOPTIX_CALL *optixPipelineCreate)(
        OptixDeviceContext context, const OptixPipelineCompileOptions *pipelineCompileOptions,
        const OptixPipelineLinkOptions *pipelineLinkOptions, const OptixProgramGroup *programGroups,
        uint32_t numProgramGroups, char *logString, size_t *logStringSize, OptixPipeline *pipeline);
    OptixResult (NVOPTIX_CALL *optixPipelineDestroy)(OptixPipeline pipeline);
    OptixResult (NVOPTIX_CALL *optixPipelineSetStackSize)(
        OptixPipeline pipeline, uint32_t directCallableStackSizeFromTraversal,
        uint32_t directCallableStackSizeFromState, uint32_t continuationStackSize,
        uint32_t maxTraversableGraphDepth);

    /* 24..37: Acceleration structures & Micromaps */
    OptixResult (NVOPTIX_CALL *optixAccelComputeMemoryUsage)(
        OptixDeviceContext context, const OptixAccelBuildOptions *accelOptions,
        const OptixBuildInput *buildInputs, uint32_t numBuildInputs, OptixAccelBufferSizes *bufferSizes);
    OptixResult (NVOPTIX_CALL *optixAccelBuild)(
        OptixDeviceContext context, CUstream stream, const OptixAccelBuildOptions *accelOptions,
        const OptixBuildInput *buildInputs, uint32_t numBuildInputs, CUdeviceptr tempBuffer,
        size_t tempBufferSizeInBytes, CUdeviceptr outputBuffer, size_t outputBufferSizeInBytes,
        OptixTraversableHandle *outputHandle, const OptixAccelEmitDesc *emittedProperties,
        uint32_t numEmittedProperties);
    OptixResult (NVOPTIX_CALL *optixAccelGetRelocationInfo)(
        OptixDeviceContext context, OptixTraversableHandle handle, OptixRelocationInfo *info);
    OptixResult (NVOPTIX_CALL *optixCheckRelocationCompatibility)(
        OptixDeviceContext context, const OptixRelocationInfo *info, int32_t *compatible);
    OptixResult (NVOPTIX_CALL *optixAccelRelocate)(
        OptixDeviceContext context, CUstream stream, const OptixRelocationInfo *info,
        const OptixRelocateInput *relocateInputs, size_t numRelocateInputs, CUdeviceptr targetAccel,
        size_t targetAccelSizeInBytes, OptixTraversableHandle *targetHandle);
    OptixResult (NVOPTIX_CALL *optixAccelCompact)(
        OptixDeviceContext context, CUstream stream, OptixTraversableHandle inputHandle,
        CUdeviceptr outputBuffer, size_t outputBufferSizeInBytes, OptixTraversableHandle *outputHandle);
    OptixResult (NVOPTIX_CALL *optixAccelEmitProperty)(
        OptixDeviceContext context, CUstream stream, OptixTraversableHandle handle,
        const OptixAccelEmitDesc *emittedProperty);
    OptixResult (NVOPTIX_CALL *optixConvertPointerToTraversableHandle)(
        OptixDeviceContext onDevice, CUdeviceptr pointer, int32_t traversableType,
        OptixTraversableHandle *traversableHandle);
    OptixResult (NVOPTIX_CALL *optixOpacityMicromapArrayComputeMemoryUsage)(
        OptixDeviceContext context, const OptixOpacityMicromapArrayBuildInput *buildInput,
        OptixMicromapBufferSizes *bufferSizes);
    OptixResult (NVOPTIX_CALL *optixOpacityMicromapArrayBuild)(
        OptixDeviceContext context, CUstream stream, const OptixOpacityMicromapArrayBuildInput *buildInput,
        const OptixMicromapBuffers *buffers);
    OptixResult (NVOPTIX_CALL *optixOpacityMicromapArrayGetRelocationInfo)(
        OptixDeviceContext context, CUdeviceptr opacityMicromapArray, OptixRelocationInfo *info);
    OptixResult (NVOPTIX_CALL *optixOpacityMicromapArrayRelocate)(
        OptixDeviceContext context, CUstream stream, const OptixRelocationInfo *info,
        CUdeviceptr targetOpacityMicromapArray, size_t targetOpacityMicromapArraySizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDisplacementMicromapArrayComputeMemoryUsage)(
        OptixDeviceContext context, const OptixDisplacementMicromapArrayBuildInput *buildInput,
        OptixMicromapBufferSizes *bufferSizes);
    OptixResult (NVOPTIX_CALL *optixDisplacementMicromapArrayBuild)(
        OptixDeviceContext context, CUstream stream, const OptixDisplacementMicromapArrayBuildInput *buildInput,
        const OptixMicromapBuffers *buffers);

    /* 38..39: SBT & Launch */
    OptixResult (NVOPTIX_CALL *optixSbtRecordPackHeader)(
        OptixProgramGroup programGroup, void *sbtRecordHeaderHostPointer);
    OptixResult (NVOPTIX_CALL *optixLaunch)(
        OptixPipeline pipeline, CUstream stream, CUdeviceptr pipelineParams, size_t pipelineParamsSize,
        const OptixShaderBindingTable *sbt, uint32_t width, uint32_t height, uint32_t depth);

    /* 40..47: Denoiser */
    OptixResult (NVOPTIX_CALL *optixDenoiserCreate)(
        OptixDeviceContext context, int32_t modelKind, const OptixDenoiserOptions *options,
        OptixDenoiser *returnHandle);
    OptixResult (NVOPTIX_CALL *optixDenoiserDestroy)(OptixDenoiser handle);
    OptixResult (NVOPTIX_CALL *optixDenoiserComputeMemoryResources)(
        const OptixDenoiser handle, uint32_t maximumInputWidth, uint32_t maximumInputHeight,
        OptixDenoiserSizes *returnSizes);
    OptixResult (NVOPTIX_CALL *optixDenoiserSetup)(
        OptixDenoiser denoiser, CUstream stream, uint32_t inputWidth, uint32_t inputHeight,
        CUdeviceptr state, size_t stateSizeInBytes, CUdeviceptr scratch, size_t scratchSizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDenoiserInvoke)(
        OptixDenoiser denoiser, CUstream stream, const OptixDenoiserParams *params,
        CUdeviceptr denoiserState, size_t denoiserStateSizeInBytes,
        const OptixDenoiserGuideLayer *guideLayer, const OptixDenoiserLayer *layers,
        uint32_t numLayers, uint32_t inputOffsetX, uint32_t inputOffsetY,
        CUdeviceptr scratch, size_t scratchSizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDenoiserComputeIntensity)(
        OptixDenoiser handle, CUstream stream, const OptixImage2D *inputImage,
        CUdeviceptr outputIntensity, CUdeviceptr scratch, size_t scratchSizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDenoiserComputeAverageColor)(
        OptixDenoiser handle, CUstream stream, const OptixImage2D *inputImage,
        CUdeviceptr outputAverageColor, CUdeviceptr scratch, size_t scratchSizeInBytes);
    OptixResult (NVOPTIX_CALL *optixDenoiserCreateWithUserModel)(
        OptixDeviceContext context, const void *data, size_t dataSizeInBytes, OptixDenoiser *returnHandle);
} OptixFunctionTable;

/* ---- Cross-platform ABI 87 layout assertions ---- */
_Static_assert(sizeof(OptixFunctionTable) == 384, "OptixFunctionTable ABI 87 size");
_Static_assert(sizeof(OptixDeviceContextOptions) == 24, "OptixDeviceContextOptions ABI 87 size");
_Static_assert(sizeof(OptixModuleCompileBoundValueEntry) == 32, "OptixModuleCompileBoundValueEntry ABI 87 size");
_Static_assert(sizeof(OptixPayloadType) == 16, "OptixPayloadType ABI 87 size");
_Static_assert(sizeof(OptixModuleCompileOptions) == 40, "OptixModuleCompileOptions ABI 87 size");
_Static_assert(sizeof(OptixPipelineCompileOptions) == 40, "OptixPipelineCompileOptions ABI 87 size");
_Static_assert(sizeof(OptixPipelineLinkOptions) == 4, "OptixPipelineLinkOptions ABI 87 size");
_Static_assert(sizeof(OptixBuiltinISOptions) == 16, "OptixBuiltinISOptions ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupSingleModule) == 16, "OptixProgramGroupSingleModule ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupHitgroup) == 48, "OptixProgramGroupHitgroup ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupCallables) == 32, "OptixProgramGroupCallables ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupDesc) == 56, "OptixProgramGroupDesc ABI 87 size");
_Static_assert(sizeof(OptixProgramGroupOptions) == 8, "OptixProgramGroupOptions ABI 87 size");
_Static_assert(sizeof(OptixStackSizes) == 28, "OptixStackSizes ABI 87 size");
_Static_assert(sizeof(OptixMotionOptions) == 12, "OptixMotionOptions ABI 87 size");
_Static_assert(sizeof(OptixAccelBuildOptions) == 20, "OptixAccelBuildOptions ABI 87 size");
_Static_assert(sizeof(OptixAccelBufferSizes) == 24, "OptixAccelBufferSizes ABI 87 size");
_Static_assert(sizeof(OptixAccelEmitDesc) == 16, "OptixAccelEmitDesc ABI 87 size");
_Static_assert(sizeof(OptixRelocationInfo) == 32, "OptixRelocationInfo ABI 87 size");
_Static_assert(sizeof(OptixBuildInputOpacityMicromap) == 48, "OptixBuildInputOpacityMicromap ABI 87 size");
_Static_assert(sizeof(OptixOpacityMicromapArrayBuildInput) == 40, "OptixOpacityMicromapArrayBuildInput ABI 87 size");
_Static_assert(sizeof(OptixDisplacementMicromapArrayBuildInput) == 40, "OptixDisplacementMicromapArrayBuildInput ABI 87 size");
_Static_assert(sizeof(OptixBuildInputDisplacementMicromap) == 96, "OptixBuildInputDisplacementMicromap ABI 87 size");
_Static_assert(sizeof(OptixMicromapBufferSizes) == 16, "OptixMicromapBufferSizes ABI 87 size");
_Static_assert(sizeof(OptixMicromapBuffers) == 32, "OptixMicromapBuffers ABI 87 size");
_Static_assert(sizeof(OptixBuildInputTriangleArray) == 240, "OptixBuildInputTriangleArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputCurveArray) == 80, "OptixBuildInputCurveArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputSphereArray) == 72, "OptixBuildInputSphereArray ABI 87 size");
_Static_assert(sizeof(OptixAabb) == 24, "OptixAabb ABI 87 size");
_Static_assert(sizeof(OptixBuildInputCustomPrimitiveArray) == 56, "OptixBuildInputCustomPrimitiveArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInputInstanceArray) == 16, "OptixBuildInputInstanceArray ABI 87 size");
_Static_assert(sizeof(OptixBuildInput) == 1032, "OptixBuildInput ABI 87 size");
_Static_assert(sizeof(OptixRelocateInput) == 24, "OptixRelocateInput ABI 87 size");
_Static_assert(sizeof(OptixInstance) == 80, "OptixInstance ABI 87 size");
_Static_assert(sizeof(OptixShaderBindingTable) == 64, "OptixShaderBindingTable ABI 87 size");
_Static_assert(sizeof(OptixImage2D) == 32, "OptixImage2D ABI 87 size");
_Static_assert(sizeof(OptixDenoiserOptions) == 12, "OptixDenoiserOptions ABI 87 size");
_Static_assert(sizeof(OptixDenoiserParams) == 32, "OptixDenoiserParams ABI 87 size");
_Static_assert(sizeof(OptixDenoiserGuideLayer) == 192, "OptixDenoiserGuideLayer ABI 87 size");
_Static_assert(sizeof(OptixDenoiserLayer) == 104, "OptixDenoiserLayer ABI 87 size");
_Static_assert(sizeof(OptixDenoiserSizes) == 56, "OptixDenoiserSizes ABI 87 size");

/* ---- SysV -> PE captured log callback ring ---- */
#define NVOPTIX_LOG_TAG_MAX  64
#define NVOPTIX_LOG_MSG_MAX  1024
#define NVOPTIX_LOG_RING_CAP 16

typedef struct nvoptix_log_entry {
    uint64_t cb_token;
    uint32_t level;
    uint32_t pad;
    char     tag[NVOPTIX_LOG_TAG_MAX];
    char     message[NVOPTIX_LOG_MSG_MAX];
} nvoptix_log_entry;

typedef struct nvoptix_log_ring {
    uint32_t          count;
    uint32_t          dropped;
    nvoptix_log_entry entries[NVOPTIX_LOG_RING_CAP];
} nvoptix_log_ring;

/* ---- Wine Unix-callout opcodes (query + 48 ABI 87 slots) ---- */
enum nvgpu_optix_unix_op {
    NVOPTIX_OP_QUERY_TABLE                                  = 0,
    NVOPTIX_OP_GET_ERROR_NAME                               = 1,
    NVOPTIX_OP_GET_ERROR_STRING                             = 2,
    NVOPTIX_OP_DEVICE_CONTEXT_CREATE                        = 3,
    NVOPTIX_OP_DEVICE_CONTEXT_DESTROY                       = 4,
    NVOPTIX_OP_DEVICE_CONTEXT_GET_PROPERTY                  = 5,
    NVOPTIX_OP_DEVICE_CONTEXT_SET_LOG_CALLBACK              = 6,
    NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_ENABLED             = 7,
    NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_LOCATION            = 8,
    NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_DATABASE_SIZES      = 9,
    NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_ENABLED             = 10,
    NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_LOCATION            = 11,
    NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_DATABASE_SIZES      = 12,
    NVOPTIX_OP_MODULE_CREATE                                = 13,
    NVOPTIX_OP_MODULE_CREATE_WITH_TASKS                     = 14,
    NVOPTIX_OP_MODULE_GET_COMPILATION_STATE                 = 15,
    NVOPTIX_OP_MODULE_DESTROY                               = 16,
    NVOPTIX_OP_BUILTIN_IS_MODULE_GET                        = 17,
    NVOPTIX_OP_TASK_EXECUTE                                 = 18,
    NVOPTIX_OP_PROGRAM_GROUP_CREATE                         = 19,
    NVOPTIX_OP_PROGRAM_GROUP_DESTROY                        = 20,
    NVOPTIX_OP_PROGRAM_GROUP_GET_STACK_SIZE                 = 21,
    NVOPTIX_OP_PIPELINE_CREATE                              = 22,
    NVOPTIX_OP_PIPELINE_DESTROY                             = 23,
    NVOPTIX_OP_PIPELINE_SET_STACK_SIZE                      = 24,
    NVOPTIX_OP_ACCEL_COMPUTE_MEMORY_USAGE                   = 25,
    NVOPTIX_OP_ACCEL_BUILD                                  = 26,
    NVOPTIX_OP_ACCEL_GET_RELOCATION_INFO                    = 27,
    NVOPTIX_OP_CHECK_RELOCATION_COMPATIBILITY               = 28,
    NVOPTIX_OP_ACCEL_RELOCATE                               = 29,
    NVOPTIX_OP_ACCEL_COMPACT                                = 30,
    NVOPTIX_OP_ACCEL_EMIT_PROPERTY                          = 31,
    NVOPTIX_OP_CONVERT_POINTER_TO_TRAVERSABLE_HANDLE        = 32,
    NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_COMPUTE_MEMORY_USAGE  = 33,
    NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_BUILD                 = 34,
    NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_GET_RELOCATION_INFO   = 35,
    NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_RELOCATE              = 36,
    NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_COMPUTE_MEMORY   = 37,
    NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_BUILD            = 38,
    NVOPTIX_OP_SBT_RECORD_PACK_HEADER                       = 39,
    NVOPTIX_OP_LAUNCH                                       = 40,
    NVOPTIX_OP_DENOISER_CREATE                              = 41,
    NVOPTIX_OP_DENOISER_DESTROY                             = 42,
    NVOPTIX_OP_DENOISER_COMPUTE_MEMORY_RESOURCES            = 43,
    NVOPTIX_OP_DENOISER_SETUP                               = 44,
    NVOPTIX_OP_DENOISER_INVOKE                              = 45,
    NVOPTIX_OP_DENOISER_COMPUTE_INTENSITY                   = 46,
    NVOPTIX_OP_DENOISER_COMPUTE_AVERAGE_COLOR               = 47,
    NVOPTIX_OP_DENOISER_CREATE_WITH_USER_MODEL              = 48,
    NVOPTIX_OP_COUNT                                        = 49,
};

typedef struct nvoptix_query_table_args {
    int32_t  result;
    uint32_t magic;
    uint32_t magic_ack;
    int32_t  abi_id;
    uint32_t num_options;
    uint32_t has_table_ptr;
    uint64_t option_keys;
    uint64_t option_values;
    uint64_t table_size;
} nvoptix_query_table_args;

typedef struct nvoptix_ctx_create_args {
    int32_t  result;
    uint32_t has_options;
    uint64_t log_ring_ptr;
    uint64_t from_ctx;
    uint32_t has_log_cb;
    int32_t  log_level;
    uint32_t validation_mode;
    uint32_t pad;
    uint64_t cb_token;
    uint64_t out_ctx;
} nvoptix_ctx_create_args;

typedef struct nvoptix_set_log_cb_args {
    int32_t  result;
    uint32_t has_log_cb;
    uint64_t log_ring_ptr;
    uint64_t ctx;
    uint64_t cb_token;
    uint32_t log_level;
    uint32_t pad;
} nvoptix_set_log_cb_args;

typedef struct nvoptix_call_args {
    int32_t  result;
    uint32_t pad;
    uint64_t log_ring_ptr;
    uint64_t ret_ptr;
    uint64_t a[12];
} nvoptix_call_args;

#endif /* NVOPTIX_UNIX_H */
