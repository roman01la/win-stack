#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
static int save_bmp(const char *path, const uint8_t *rgba, int w, int h, int pitch) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int row_stride = (w * 3 + 3) & ~3;
    int img_size = row_stride * h;
    uint8_t hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    uint32_t fsize = 54 + img_size;
    memcpy(hdr + 2, &fsize, 4);
    uint32_t off = 54; memcpy(hdr + 10, &off, 4);
    uint32_t biSize = 40; memcpy(hdr + 14, &biSize, 4);
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    uint16_t planes = 1, bpp = 24;
    memcpy(hdr + 26, &planes, 2);
    memcpy(hdr + 28, &bpp, 2);
    memcpy(hdr + 34, &img_size, 4);
    int ok = fwrite(hdr, 1, 54, f) == 54;
    uint8_t *row = (uint8_t *)calloc(1, row_stride);
    if (!row) ok = 0;
    for (int y = h - 1; ok && y >= 0; y--) {
        const uint8_t *src = rgba + y * pitch;
        for (int x = 0; x < w; x++) {
            row[x * 3 + 0] = src[x * 4 + 2]; /* B */
            row[x * 3 + 1] = src[x * 4 + 1]; /* G */
            row[x * 3 + 2] = src[x * 4 + 0]; /* R */
        }
        ok = fwrite(row, 1, row_stride, f) == (size_t)row_stride;
    }
    free(row);
    return fclose(f) == 0 && ok;
}

/* Identify the loaded implementation even if the prefix contains a different
 * copy from the launcher's DLL directory. String markers are a smoke check.
 * Log the full path so results can be attributed to the correct DLL. */
static int check_module(const wchar_t *name, const char *marker) {
    HMODULE module = GetModuleHandleW(name);
    wchar_t path[32768];
    DWORD n = module ? GetModuleFileNameW(module, path, 32768) : 0;
    if (!n || n >= 32768) {
        fprintf(stderr, "Missing loaded module %ls\n", name);
        return 0;
    }
    printf("Loaded %ls\n", path);
    if (!marker)
        return 1;
    /* A Wine builtin can report a virtual system32 path whose on-disk
     * contents belong to a different renderer. Check the loaded image. */
    MEMORY_BASIC_INFORMATION region;
    const char *start = (const char *)module;
    size_t len = strlen(marker);
    int found = 0;
    while (VirtualQuery(start, &region, sizeof(region)) == sizeof(region) &&
           region.AllocationBase == (void *)module && region.RegionSize) {
        if (region.State == MEM_COMMIT &&
            !(region.Protect & (PAGE_NOACCESS | PAGE_GUARD)) &&
            (region.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
                               PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))) {
            for (size_t i = 0; i + len <= region.RegionSize; ++i) {
                if (start[i] == marker[0] && !memcmp(start + i, marker, len)) {
                    found = 1;
                    break;
                }
            }
        }
        if (found)
            break;
        start += region.RegionSize;
    }
    if (!found)
        fprintf(stderr, "Expected %s marker missing from %ls\n", marker, name);
    return found;
}

/* Resolve Vulkan on the loader already selected by D3D. Match the DXGI
 * adapter by PCI IDs and, when Wine exposes one, its locally unique ID. */
static int check_vulkan(UINT vendor, UINT device, LUID luid) {
    const wchar_t *name = GetModuleHandleW(L"winevulkan.dll") ? L"winevulkan.dll" : L"vulkan-1.dll";
    if (!check_module(name, NULL)) return 0;
    HMODULE loader = GetModuleHandleW(name);
    PFN_vkGetInstanceProcAddr get =
        (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(loader, "vkGetInstanceProcAddr");
    if (!get) return 0;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)(void *)get(NULL, "vkCreateInstance");
    if (!create) return 0;
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
        .pApplicationName = "dx_rtx5070_backend",
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    VkInstance instance;
    if (create(&ci, NULL, &instance) != VK_SUCCESS) return 0;
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)(void *)get(instance, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices enumerate =
        (PFN_vkEnumeratePhysicalDevices)(void *)get(instance, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties2 properties =
        (PFN_vkGetPhysicalDeviceProperties2)(void *)get(instance, "vkGetPhysicalDeviceProperties2");
    VkPhysicalDevice *devices = NULL;
    uint32_t count = 0;
    int matches = 0, nvk = 0;
    if (!destroy || !enumerate || !properties ||
        enumerate(instance, &count, NULL) != VK_SUCCESS || !count) goto done;
    devices = calloc(count, sizeof(*devices));
    if (!devices || enumerate(instance, &count, devices) != VK_SUCCESS) goto done;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceIDProperties id = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceDriverProperties driver = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, .pNext = &id,
        };
        VkPhysicalDeviceProperties2 info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver,
        };
        properties(devices[i], &info);
        VkPhysicalDeviceProperties *p = &info.properties;
        printf("PID %lu Vulkan %u.%u.%u %s (%04x:%04x) driver %u %s %s%s\n",
               (unsigned long)GetCurrentProcessId(), VK_API_VERSION_MAJOR(p->apiVersion),
               VK_API_VERSION_MINOR(p->apiVersion), VK_API_VERSION_PATCH(p->apiVersion),
               p->deviceName, p->vendorID, p->deviceID, driver.driverID, driver.driverName,
               driver.driverInfo, id.deviceLUIDValid ? " (LUID available)" : "");
        if (p->vendorID != vendor || p->deviceID != device) continue;
        if (id.deviceLUIDValid && memcmp(&luid, id.deviceLUID, VK_LUID_SIZE)) continue;
        matches++;
        const char *bk = getenv("NVK_BACKEND");
        int expect_nv = !bk || strncmp(bk, "nvidia-linux", 12) == 0;
        nvk = expect_nv ? (driver.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY)
                        : (driver.driverID == VK_DRIVER_ID_MESA_NVK);
    }
done:
    if (destroy) destroy(instance, NULL);
    free(devices);
    if (matches != 1 || !nvk) fprintf(stderr, "Could not match DXGI adapter to Vulkan driver in this process\n");
    return matches == 1 && nvk;
}

static int check_backend(UINT vendor, UINT device, LUID luid, int dx12) {
    if (vendor != 0x10de || device != 0x2f04) {
        fprintf(stderr, "Wrong adapter, expected 10de:2f04\n");
        return 0;
    }
    const char *bk = getenv("NVK_BACKEND");
    const char *d3d12_marker = (bk && strcmp(bk, "nvidia-linux-d3d12") == 0) ? NULL : "vkd3d-proton";
    return check_module(L"dxgi.dll", "DXVK_LOG_LEVEL") && check_vulkan(vendor, device, luid) &&
           (dx12 ? (check_module(L"d3d12.dll", NULL) &&
                    check_module(L"d3d12core.dll", d3d12_marker))
                 : check_module(L"d3d11.dll", "DXVK_LOG_LEVEL"));
}
#define CHECK_HR(call)                                                                             \
    do {                                                                                           \
        HRESULT result_ = (call);                                                                  \
        if (FAILED(result_)) {                                                                     \
            fprintf(stderr, "%s failed: 0x%08lx\n", #call, (unsigned long)result_);                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
#endif

typedef struct {
    float x, y, z, r, g, b;
} Vertex;

/* Compare RGBA across the image against analytic barycentric interpolation.
 * Ignore a narrow edge band where quantized rasterization can change coverage. */
static int check_frame(const uint8_t *image, unsigned pitch, int w, int h, const Vertex *crystal,
                       int frame) {
    const Vertex dx12[] = {{0, .75f, 0, .1f, .95f, .35f},    {.65f, -.55f, 0, .1f, .55f, 1},
                           {-.65f, -.55f, 0, 1, .25f, .35f}, {0, -.75f, 0, 1, .85f, .1f},
                           {-.55f, .45f, 0, .2f, .95f, .9f}, {.55f, .45f, 0, .95f, .2f, .9f}};
    int errors = 0, tested = 0, foreground = 0;
    const float t = frame * .02f, c = cosf(t), s = sinf(t);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float u = (2 * x + 1.f) / w - 1.f, v = 1.f - (2 * y + 1.f) / h;
            if (crystal) {
                float q = u * w / h;
                u = q * c + v * s;
                v = v * c - q * s;
            }
            float r = crystal ? .06f : .04f, g = crystal ? .08f : .12f, b = crystal ? .16f : .08f;
            int covered = 0, edge = 0;
            for (int i = 0; i < (crystal ? 18 : 6); i += 3) {
                const Vertex *a = (crystal ? crystal : dx12) + i;
                float ax = a[0].x - a[2].x, ay = a[0].y - a[2].y;
                float bx = a[1].x - a[2].x, by = a[1].y - a[2].y;
                float det = ax * by - bx * ay;
                float k = ((u - a[2].x) * by - (v - a[2].y) * bx) / det;
                float l = ((v - a[2].y) * ax - (u - a[2].x) * ay) / det, m = 1 - k - l;
                float d = fminf(k, fminf(l, m));
                if (fabsf(d) < .0002f)
                    edge = 1;
                if (d < 0)
                    continue;
                covered = 1;
                float wave =
                    crystal ? .85f + .15f * sinf((u + 1) * 9 + t * 4) * cosf((v + 1) * 9 - t * 3)
                            : 1.f;
                r = wave * (k * a[0].r + l * a[1].r + m * a[2].r);
                g = wave * (k * a[0].g + l * a[1].g + m * a[2].g);
                b = wave * (k * a[0].b + l * a[1].b + m * a[2].b);
            }
            if (edge)
                continue;
            const uint8_t *p = image + y * pitch + x * 4;
            tested++;
            foreground += covered;
            if (labs(p[0] - lroundf(255 * r)) > 2 || labs(p[1] - lroundf(255 * g)) > 2 ||
                labs(p[2] - lroundf(255 * b)) > 2 || p[3] != 255)
                errors++;
        }
    printf("Reference comparison frame=%d checked=%d shaded=%d mismatches=%d\n", frame, tested,
           foreground, errors);
    return tested > (w * h * 99) / 100 && foreground > 0 && errors == 0;
}
