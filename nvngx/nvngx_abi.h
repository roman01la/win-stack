/*
 * SPDX-License-Identifier: MIT
 *
 * Clean-room public NVIDIA NGX SDK ABI definitions for Wine/NVK.
 * NVSDK_NGX_Parameter vtable order matches MSVC x64 reverse-overload layout
 * (verified against nvngx_dlss.dll 310.4.0.0).
 */
#ifndef NVNGX_ABI_H
#define NVNGX_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  define NVSDK_CONV __cdecl
#  define NVSDK_API __declspec(dllexport)
#else
#  define NVSDK_CONV
#  define NVSDK_API
#  ifndef wchar_t
#    include <wchar.h>
#  endif
#endif

typedef uint32_t NVSDK_NGX_Result;

#define NVSDK_NGX_Result_Success                       0x00000001U
#define NVSDK_NGX_Result_Fail                          0xBAD00000U
#define NVSDK_NGX_Result_FAIL_FeatureNotSupported      0xBAD00001U
#define NVSDK_NGX_Result_FAIL_PlatformError            0xBAD00002U
#define NVSDK_NGX_Result_FAIL_FeatureAlreadyExists     0xBAD00003U
#define NVSDK_NGX_Result_FAIL_FeatureNotFound          0xBAD00004U
#define NVSDK_NGX_Result_FAIL_InvalidParameter         0xBAD00005U
#define NVSDK_NGX_Result_FAIL_ScratchBufferTooSmall    0xBAD00006U
#define NVSDK_NGX_Result_FAIL_NotInitialized           0xBAD00007U
#define NVSDK_NGX_Result_FAIL_UnsupportedInputFormat   0xBAD00008U
#define NVSDK_NGX_Result_FAIL_RWFlagMissing            0xBAD00009U
#define NVSDK_NGX_Result_FAIL_MissingInput             0xBAD0000AU
#define NVSDK_NGX_Result_FAIL_UnableToInitializeFeature 0xBAD0000BU
#define NVSDK_NGX_Result_FAIL_OutOfDate                0xBAD0000CU
#define NVSDK_NGX_Result_FAIL_OutOfGPUMemory           0xBAD0000DU
#define NVSDK_NGX_Result_FAIL_UnsupportedFormat        0xBAD0000EU
#define NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath 0xBAD0000FU
#define NVSDK_NGX_Result_FAIL_UnsupportedParameter     0xBAD00010U
#define NVSDK_NGX_Result_FAIL_Denied                   0xBAD00011U
#define NVSDK_NGX_Result_FAIL_NotImplemented           0xBAD00012U

#define NVSDK_NGX_SUCCEED(v) (((v) & 0xFFF00000U) != NVSDK_NGX_Result_Fail)
#define NVSDK_NGX_FAILED(v)  (((v) & 0xFFF00000U) == NVSDK_NGX_Result_Fail)

typedef enum NVSDK_NGX_Version {
    NVSDK_NGX_Version_API = 0x0000015
} NVSDK_NGX_Version;

typedef enum NVSDK_NGX_Feature {
    NVSDK_NGX_Feature_Reserved0             = 0,
    NVSDK_NGX_Feature_SuperSampling         = 1,
    NVSDK_NGX_Feature_InPainting            = 2,
    NVSDK_NGX_Feature_ImageSuperResolution  = 3,
    NVSDK_NGX_Feature_SlowMotion            = 4,
    NVSDK_NGX_Feature_VideoSuperResolution  = 5,
    NVSDK_NGX_Feature_Reserved1             = 6,
    NVSDK_NGX_Feature_Reserved2             = 7,
    NVSDK_NGX_Feature_Reserved3             = 8,
    NVSDK_NGX_Feature_ImageSignalProcessing = 9,
    NVSDK_NGX_Feature_DeepResolve           = 10,
    NVSDK_NGX_Feature_FrameGeneration       = 11,
    NVSDK_NGX_Feature_DeepDVC               = 12,
    NVSDK_NGX_Feature_RayReconstruction     = 13,
    NVSDK_NGX_Feature_Reserved14            = 14,
    NVSDK_NGX_Feature_Reserved15            = 15,
    NVSDK_NGX_Feature_Reserved16            = 16,
    NVSDK_NGX_Feature_Count                 = 17,
    NVSDK_NGX_Feature_Reserved_SDK          = 32764,
    NVSDK_NGX_Feature_Reserved_Core         = 32765,
    NVSDK_NGX_Feature_Reserved_Unknown      = 32766
} NVSDK_NGX_Feature;

typedef enum NVSDK_NGX_Feature_Support_Result {
    NVSDK_NGX_FeatureSupportResult_Supported                    = 0,
    NVSDK_NGX_FeatureSupportResult_CheckNotPresent              = 1,
    NVSDK_NGX_FeatureSupportResult_DriverVersionUnsupported     = 2,
    NVSDK_NGX_FeatureSupportResult_AdapterUnsupported           = 4,
    NVSDK_NGX_FeatureSupportResult_OSVersionUnsupported         = 8,
    NVSDK_NGX_FeatureSupportResult_FeatureUnsupported           = 16
} NVSDK_NGX_Feature_Support_Result;

typedef enum NVSDK_NGX_EngineType {
    NVSDK_NGX_ENGINE_TYPE_CUSTOM = 0,
    NVSDK_NGX_ENGINE_TYPE_UNREAL = 1,
    NVSDK_NGX_ENGINE_TYPE_UNITY  = 2,
    NVSDK_NGX_ENGINE_TYPE_OMNIVERSE = 3
} NVSDK_NGX_EngineType;

typedef enum NVSDK_NGX_Application_Identifier_Type {
    NVSDK_NGX_Application_Identifier_Type_Application_Id = 0,
    NVSDK_NGX_Application_Identifier_Type_Project_Id     = 1
} NVSDK_NGX_Application_Identifier_Type;

typedef enum NVSDK_NGX_Logging_Level {
    NVSDK_NGX_LOGGING_LEVEL_OFF     = 0,
    NVSDK_NGX_LOGGING_LEVEL_ON      = 1,
    NVSDK_NGX_LOGGING_LEVEL_VERBOSE = 2,
    NVSDK_NGX_LOGGING_LEVEL_NUM     = 3
} NVSDK_NGX_Logging_Level;

typedef void (NVSDK_CONV *NVSDK_NGX_AppLogCallback)(
    const char *message, NVSDK_NGX_Logging_Level loggingLevel, NVSDK_NGX_Feature sourceComponent);

typedef struct NVSDK_NGX_Handle {
    unsigned int Id;
} NVSDK_NGX_Handle;

typedef struct NVSDK_NGX_ProjectIdDescription {
    const char *ProjectId;
    NVSDK_NGX_EngineType EngineType;
    const char *EngineVersion;
} NVSDK_NGX_ProjectIdDescription;

typedef struct NVSDK_NGX_Application_Identifier {
    NVSDK_NGX_Application_Identifier_Type IdentifierType;
    union {
        NVSDK_NGX_ProjectIdDescription ProjectDesc;
        unsigned long long ApplicationId;
    } v;
} NVSDK_NGX_Application_Identifier;

typedef struct NVSDK_NGX_PathListInfo {
    const wchar_t * const *Path;
    unsigned int Length;
} NVSDK_NGX_PathListInfo;

typedef struct NVSDK_NGX_LoggingInfo {
    NVSDK_NGX_AppLogCallback LoggingCallback;
    NVSDK_NGX_Logging_Level MinimumLoggingLevel;
    int DisableOtherLoggingSinks;
} NVSDK_NGX_LoggingInfo;

typedef struct NVSDK_NGX_FeatureCommonInfo_Internal NVSDK_NGX_FeatureCommonInfo_Internal;

typedef struct NVSDK_NGX_FeatureCommonInfo {
    NVSDK_NGX_PathListInfo PathListInfo;
    NVSDK_NGX_FeatureCommonInfo_Internal *InternalData;
    NVSDK_NGX_LoggingInfo LoggingInfo;
} NVSDK_NGX_FeatureCommonInfo;

typedef struct NVSDK_NGX_FeatureDiscoveryInfo {
    NVSDK_NGX_Version SDKVersion;
    NVSDK_NGX_Feature FeatureID;
    NVSDK_NGX_Application_Identifier Identifier;
    const wchar_t *ApplicationDataPath;
    const NVSDK_NGX_FeatureCommonInfo *FeatureInfo;
} NVSDK_NGX_FeatureDiscoveryInfo;

typedef struct NVSDK_NGX_FeatureRequirement {
    NVSDK_NGX_Feature_Support_Result FeatureSupported;
    unsigned int MinHWArchitecture;
    char MinOSVersion[255];
} NVSDK_NGX_FeatureRequirement;

/* Opaque resource / D3D / Vulkan forward declarations */
typedef struct ID3D11Resource ID3D11Resource;
typedef struct ID3D12Resource ID3D12Resource;
typedef struct NVSDK_NGX_Parameter NVSDK_NGX_Parameter;

/*
 * Exact MSVC x64 virtual function table for NVSDK_NGX_Parameter.
 * MSVC orders overloaded virtual methods in REVERSE declaration order per
 * overload name group. Confirmed by disassembly of nvngx_dlss.dll 310.4.0.0:
 *   +0x18 (slot  3) = Set(const char*, int)
 *   +0x60 (slot 12) = Get(const char*, unsigned int*) const
 *   +0x70 (slot 14) = Get(const char*, float*) const
 */
typedef struct NVSDK_NGX_Parameter_Vtbl {
    void             (NVSDK_CONV *SetVoidPointer)(NVSDK_NGX_Parameter *self, const char *name, void *value);
    void             (NVSDK_CONV *SetD3d12Resource)(NVSDK_NGX_Parameter *self, const char *name, ID3D12Resource *value);
    void             (NVSDK_CONV *SetD3d11Resource)(NVSDK_NGX_Parameter *self, const char *name, ID3D11Resource *value);
    void             (NVSDK_CONV *SetI)(NVSDK_NGX_Parameter *self, const char *name, int value);
    void             (NVSDK_CONV *SetUI)(NVSDK_NGX_Parameter *self, const char *name, unsigned int value);
    void             (NVSDK_CONV *SetD)(NVSDK_NGX_Parameter *self, const char *name, double value);
    void             (NVSDK_CONV *SetF)(NVSDK_NGX_Parameter *self, const char *name, float value);
    void             (NVSDK_CONV *SetULL)(NVSDK_NGX_Parameter *self, const char *name, unsigned long long value);

    NVSDK_NGX_Result (NVSDK_CONV *GetVoidPointer)(const NVSDK_NGX_Parameter *self, const char *name, void **out);
    NVSDK_NGX_Result (NVSDK_CONV *GetD3d12Resource)(const NVSDK_NGX_Parameter *self, const char *name, ID3D12Resource **out);
    NVSDK_NGX_Result (NVSDK_CONV *GetD3d11Resource)(const NVSDK_NGX_Parameter *self, const char *name, ID3D11Resource **out);
    NVSDK_NGX_Result (NVSDK_CONV *GetI)(const NVSDK_NGX_Parameter *self, const char *name, int *out);
    NVSDK_NGX_Result (NVSDK_CONV *GetUI)(const NVSDK_NGX_Parameter *self, const char *name, unsigned int *out);
    NVSDK_NGX_Result (NVSDK_CONV *GetD)(const NVSDK_NGX_Parameter *self, const char *name, double *out);
    NVSDK_NGX_Result (NVSDK_CONV *GetF)(const NVSDK_NGX_Parameter *self, const char *name, float *out);
    NVSDK_NGX_Result (NVSDK_CONV *GetULL)(const NVSDK_NGX_Parameter *self, const char *name, unsigned long long *out);

    void             (NVSDK_CONV *Reset)(NVSDK_NGX_Parameter *self);
} NVSDK_NGX_Parameter_Vtbl;

struct NVSDK_NGX_Parameter {
    const NVSDK_NGX_Parameter_Vtbl *lpVtbl;
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, SetVoidPointer) == 0x00, "SetVoidPointer offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, SetI)           == 0x18, "SetI offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, SetULL)         == 0x38, "SetULL offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, GetVoidPointer) == 0x40, "GetVoidPointer offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, GetUI)          == 0x60, "GetUI offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, GetF)           == 0x70, "GetF offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, GetULL)         == 0x78, "GetULL offset");
_Static_assert(offsetof(NVSDK_NGX_Parameter_Vtbl, Reset)          == 0x80, "Reset offset");
_Static_assert(sizeof(NVSDK_NGX_Parameter_Vtbl) == 17 * sizeof(void *), "vtable size");
#endif

/* Internal constructor/destructor implemented in ngx_params.c */
NVSDK_NGX_Parameter *ngx_params_create(void);
void ngx_params_destroy(NVSDK_NGX_Parameter *params);

#endif /* NVNGX_ABI_H */
