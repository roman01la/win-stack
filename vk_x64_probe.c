#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

int main(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk_x64_probe", .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, NULL, &inst);
    if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed: %d\n", r); return 1; }
    uint32_t n = 0;
    int found = 0;
    VkPhysicalDevice *devs = NULL;
    r = vkEnumeratePhysicalDevices(inst, &n, NULL);
    if (r != VK_SUCCESS || n == 0) goto out;
    devs = calloc(n, sizeof(*devs));
    if (!devs) goto out;
    r = vkEnumeratePhysicalDevices(inst, &n, devs);
    if (r != VK_SUCCESS) goto out;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceDriverProperties driver = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
        VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver };
        vkGetPhysicalDeviceProperties2(devs[i], &props);
        VkPhysicalDeviceProperties p = props.properties;
        printf("GPU[%u] %s (vendor=0x%04x device=0x%04x api=%u.%u.%u driver=%s %s)\n",
               i, p.deviceName, p.vendorID, p.deviceID, VK_API_VERSION_MAJOR(p.apiVersion),
               VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion),
               driver.driverName, driver.driverInfo);
        if (p.vendorID == 0x10de && p.deviceID == 0x2f04 &&
            driver.driverID == VK_DRIVER_ID_MESA_NVK && p.apiVersion >= VK_API_VERSION_1_4)
            found = 1;
    }
out:
    if (!found) fprintf(stderr, "No Vulkan 1.4 NVK RTX 5070 (enumeration status %d)\n", r);
    free(devs);
    vkDestroyInstance(inst, NULL);
    return found ? 0 : 1;
}
