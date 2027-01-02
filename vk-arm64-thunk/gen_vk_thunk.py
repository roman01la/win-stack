#!/usr/bin/env python3
"""
Deterministic Vulkan RPC & SPSC-ring marshaling code generator.
Reads Khronos vk.xml + vk_thunk_entrypoints.txt and emits:
  - gen_vk_thunk_ops.h
  - gen_vk_thunk_structs.h
  - gen_vk_thunk_client.inc
  - gen_vk_thunk_server.inc
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ALLOWED_PLATFORMS = {None, "", "metal"}

# Entrypoints implemented manually in vk_thunk_client.c / nvk_vkd.c
HANDWRITTEN_CMDS = {
    "vkGetInstanceProcAddr",
    "vkGetDeviceProcAddr",
    "vkGetPhysicalDeviceProcAddr",
    "vkEnumerateInstanceExtensionProperties",
    "vkEnumerateInstanceLayerProperties",
    "vkEnumerateInstanceVersion",
    "vkEnumerateDeviceExtensionProperties",
    "vkEnumerateDeviceLayerProperties",
    "vkCreateInstance",
    "vkDestroyInstance",
    "vkEnumeratePhysicalDevices",
    "vkEnumeratePhysicalDeviceGroups",
    "vkEnumeratePhysicalDeviceGroupsKHR",
    "vkCreateDevice",
    "vkDestroyDevice",
    "vkGetDeviceQueue",
    "vkGetDeviceQueue2",
    "vkCreateCommandPool",
    "vkDestroyCommandPool",
    "vkResetCommandPool",
    "vkAllocateCommandBuffers",
    "vkFreeCommandBuffers",
    "vkEndCommandBuffer",
    "vkResetCommandBuffer",
    "vkAllocateMemory",
    "vkFreeMemory",
    "vkMapMemory",
    "vkUnmapMemory",
    "vkMapMemory2",
    "vkMapMemory2KHR",
    "vkUnmapMemory2",
    "vkUnmapMemory2KHR",
    "vkQueueSubmit",
    "vkQueueSubmit2",
    "vkQueueSubmit2KHR",
    "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
    "vkBindBufferMemory",
    "vkBindBufferMemory2",
    "vkBindBufferMemory2KHR",
    "vkGetBufferDeviceAddress",
    "vkGetBufferDeviceAddressKHR",
    "vkGetBufferDeviceAddressEXT",
    "vkGetAccelerationStructureDeviceAddressKHR",
    "vkCreateImageView",
    "vkDestroyImageView",
    "vkCreateSampler",
    "vkDestroySampler",
    "vkCreateSemaphore",
    "vkDestroySemaphore",
    "vkGetSemaphoreCounterValue",
    "vkGetSemaphoreCounterValueKHR",
    "vkWaitSemaphores",
    "vkWaitSemaphoresKHR",
    "vkWaitForFences",
    "vkGetDescriptorEXT",
    "vkCreateDebugUtilsMessengerEXT",
    "vkDestroyDebugUtilsMessengerEXT",
    "vkSubmitDebugUtilsMessageEXT",
    "vkGetBufferOpaqueCaptureDescriptorDataEXT",
    "vkGetImageOpaqueCaptureDescriptorDataEXT",
    "vkGetImageViewOpaqueCaptureDescriptorDataEXT",
    "vkGetSamplerOpaqueCaptureDescriptorDataEXT",
    "vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT",
    # WSI (CAMetalLayer handled locally; VK_KHR_display forwarded where needed)
    "vkCreateMetalSurfaceEXT",
    "vkDestroySurfaceKHR",
    "vkGetPhysicalDeviceSurfaceSupportKHR",
    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    "vkGetPhysicalDeviceSurfaceCapabilities2KHR",
    "vkGetPhysicalDeviceSurfaceCapabilities2EXT",
    "vkGetPhysicalDeviceSurfaceFormatsKHR",
    "vkGetPhysicalDeviceSurfaceFormats2KHR",
    "vkGetPhysicalDeviceSurfacePresentModesKHR",
    "vkGetPhysicalDeviceSurfacePresentModes2EXT",
    "vkCreateSwapchainKHR",
    "vkDestroySwapchainKHR",
    "vkGetSwapchainImagesKHR",
    "vkAcquireNextImageKHR",
    "vkAcquireNextImage2KHR",
    "vkQueuePresentKHR",
    "vkReleaseSwapchainImagesEXT",
    "vkReleaseSwapchainImagesKHR",
    "vkSetHdrMetadataEXT",
    "vkGetSwapchainStatusKHR",
}

# Skip platform-foreign or unused experimental entrypoints
SKIP_SUBSTRINGS = (
    "Wayland", "Xcb", "Xlib", "Android", "ANDROID", "Win32", "DirectFB",
    "Screen", "QNX", "Ohos", "OHOS", "GGP", "ViSurface", "IOSSurface",
    "MacOSSurface", "Fuchsia", "FUCHSIA", "NvSci", "NVSCISYNC", "Drm", "DRM", "Zircon",
    "Winrt", "RandR", "QCOM", "Ubm", "FUCHSIA", "HUAWEI", "SEC",
    "ARM", "INTEL", "GOOGLE_display", "PerformanceConfiguration",
    "ExternalMemory", "ExternalSemaphore", "ExternalFence", "Video",
    "OpticalFlow", "Micromap",
    "GeneratedCommandsNV", "IndirectCommandsLayoutNV",
    "Tensor", "DataGraph", "ClusterAcceleration", "PartitionedAcceleration",
    "TileProperties", "ShaderEXT", "ShadersEXT", "PipelineBinary",
    "HostMappingVALVE", "MemoryMetalHandle", "ExportMetalObjects",
    "ExternalComputeQueue", "AntiLag", "Latency", "SwapchainTime",
    "DeviceAddressCommands", "InternalHandleNV", "GetDescriptorSetLayoutHost",
    "ResourceHeap", "SamplerHeap", "WriteResourceDescriptors",
    "WriteSamplerDescriptors", "BufferCaptureDescriptor",
    "OpaqueCaptureDescriptorData", "CheckpointData", "OutOfBand",
    "QueueSetPerfHint", "DisplayPowerControl", "RegisterDisplayEvent",
    "GetSwapchainCounter", "CreateSharedSwapchains", "D3D12",
    "Cuda", "SubpassShading", "PerformanceQuery",
    "GetPhysicalDevicePresentRectangles",
    "AcquireDrmDisplay",
    "AcquirePerformanceLock", "ReleasePerformanceLock",
)

# Extra commands that always travel via device async-control ring
# NOTE: Keep vkDestroyImage/Buffer/Pipeline/PipelineLayout/DescriptorSetLayout
# synchronous so they drain CTRL_RING (finishing async vkDestroyImageView/BufferView)
# and never race with D3D12 placed-resource reuse or in-flight CMD_RING recording.
ASYNC_CTRL_RING_CMDS = {
    "vkUpdateDescriptorSets",
    "vkUpdateDescriptorSetWithTemplate",
    "vkUpdateDescriptorSetWithTemplateKHR",
    "vkDestroyShaderModule",
    "vkDestroyPipelineCache",
}

# Thread-safe commands that never depend on queued vkUpdateDescriptorSet* or
# async vkDestroyImageView/vkDestroyBufferView calls in ctrl_ring.
NO_CTRL_DRAIN_CMDS = {
    "vkCreateGraphicsPipelines",
    "vkCreateComputePipelines",
    "vkCreateRayTracingPipelinesKHR",
    "vkCreateRayTracingPipelinesNV",
    "vkCreateShaderModule",
    "vkDestroyShaderModule",
    "vkGetPipelineCacheData",
    "vkMergePipelineCaches",
    "vkCreateImage",
    "vkCreateBuffer",
    "vkCreateBufferView",
    "vkCreateSampler",
    "vkCreateSamplerYcbcrConversion",
    "vkCreateSamplerYcbcrConversionKHR",
    "vkGetImageMemoryRequirements",
    "vkGetImageMemoryRequirements2",
    "vkGetImageMemoryRequirements2KHR",
    "vkGetDeviceImageMemoryRequirements",
    "vkGetDeviceImageMemoryRequirementsKHR",
    "vkGetBufferMemoryRequirements",
    "vkGetBufferMemoryRequirements2",
    "vkGetBufferMemoryRequirements2KHR",
    "vkGetDeviceBufferMemoryRequirements",
    "vkGetDeviceBufferMemoryRequirementsKHR",
    "vkBindImageMemory",
    "vkBindImageMemory2",
    "vkBindImageMemory2KHR",
    "vkBindBufferMemory",
    "vkBindBufferMemory2",
    "vkBindBufferMemory2KHR",
    "vkGetBufferDeviceAddress",
    "vkGetBufferDeviceAddressKHR",
    "vkGetBufferDeviceAddressEXT",
    "vkGetImageSubresourceLayout",
    "vkGetImageSubresourceLayout2",
    "vkGetImageSubresourceLayout2KHR",
    "vkGetImageSubresourceLayout2EXT",
    "vkCreateFramebuffer",
    "vkCreateRenderPass",
    "vkCreateRenderPass2",
    "vkCreateRenderPass2KHR",
    "vkCreatePipelineLayout",
    "vkCreateDescriptorSetLayout",
    "vkCreateDescriptorPool",
    "vkAllocateDescriptorSets",
    "vkCreateCommandPool",
    "vkCreateFence",
    "vkCreateSemaphore",
    "vkCreateEvent",
    "vkCreateQueryPool",
    "vkGetFenceStatus",
    "vkWaitForFences",
    "vkResetFences",
    "vkGetEventStatus",
    "vkSetEvent",
    "vkResetEvent",
    "vkGetDescriptorSetLayoutSupport",
    "vkGetDescriptorSetLayoutSupportKHR",
    "vkCreateAccelerationStructureKHR",
    "vkGetAccelerationStructureBuildSizesKHR",
    "vkGetAccelerationStructureDeviceAddressKHR",
    "vkCreateIndirectCommandsLayoutEXT",
    "vkCreateIndirectExecutionSetEXT",
    "vkGetGeneratedCommandsMemoryRequirementsEXT",
    "vkUpdateIndirectExecutionSetPipelineEXT",
    "vkUpdateIndirectExecutionSetShaderEXT",
}

POD_UNIONS = {
    "VkClearColorValue",
    "VkClearValue",
    "VkPerformanceCounterResultKHR",
    "VkPipelineExecutableStatisticValueKHR",
    "VkAccelerationStructureMotionInstanceDataNV",
}

DISPATCHABLE_TYPES = {
    "VkInstance", "VkPhysicalDevice", "VkDevice", "VkQueue", "VkCommandBuffer",
}

# Structs with known non-pointer / void* user-data fields or exotic internals
SKIP_STRUCTS = {
    "VkAllocationCallbacks",
    "VkBaseInStructure",
    "VkBaseOutStructure",
    "VkDebugUtilsMessengerCallbackDataEXT",
    "VkDebugUtilsMessengerCreateInfoEXT",
    "VkDebugReportCallbackCreateInfoEXT",
    "VkDeviceFaultInfoEXT",
    "VkDeviceFaultCountsEXT",
    "VkDeviceFaultAddressInfoEXT",
    "VkDeviceFaultVendorInfoEXT",
    "VkDeviceFaultVendorBinaryHeaderVersionOneEXT",
    "VkPerformanceQueryReservationInfoKHR",
}

# Only include structs/commands guarded by standard core or metal
def is_valid_api(elem):
    api = elem.get("api")
    if api is None:
        return True
    return "vulkan" in api.split(",")


def parse_member(elem):
    """Return dict describing a <member> or <param>."""
    name_el = elem.find("name")
    type_el = elem.find("type")
    if name_el is None or type_el is None:
        return None
    name = name_el.text.strip()
    typ = type_el.text.strip()
    raw = "".join(t for t in elem.itertext()).strip()
    # Count pointers before name
    before_name = raw.split(name)[0] if name in raw else raw
    # remove array suffix
    is_const = "const" in before_name.split()
    ptr_depth = before_name.count("*")
    is_const_ptr = bool(re.search(r"\*\s*const\s*\*", before_name))
    # fixed array length inside [...]
    arr_match = re.findall(r"\[([^\]]+)\]", raw)
    # Enum constant inside <enum>
    enum_el = elem.find("enum")
    fixed_len = None
    if arr_match:
        fixed_len = arr_match[0].strip()
    if elem.find("enum") is not None and "[" in raw:
        fixed_len = elem.find("enum").text.strip()
    # len attribute
    len_attr = elem.get("len")
    altlen_attr = elem.get("altlen")
    if altlen_attr and ("latexmath" in (len_attr or "")):
        len_attr = altlen_attr
    if len_attr:
        len_attr = len_attr.strip()
    return {
        "name": name,
        "type": typ,
        "raw": raw,
        "is_const": is_const,
        "is_const_ptr": is_const_ptr,
        "ptr_depth": ptr_depth,
        "fixed_len": fixed_len,
        "len": len_attr,
        "optional": elem.get("optional", ""),
        "values": elem.get("values", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--entrypoints", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(args.xml)
    root = tree.getroot()

    # Collect disallowed types/commands from foreign-platform extensions
    ext_disallowed_cmds = set()
    ext_disallowed_types = set()
    ext_allowed_cmds = set()
    ext_allowed_types = set()
    for ext in root.findall("./extensions/extension"):
        plat = ext.get("platform")
        sup = ext.get("supported", "vulkan")
        bad = (plat not in ALLOWED_PLATFORMS) or ("vulkan" not in sup.split(","))
        for req in ext.findall("require"):
            for cmd in req.findall("command"):
                cn = cmd.get("name")
                if bad:
                    ext_disallowed_cmds.add(cn)
                else:
                    ext_allowed_cmds.add(cn)
            for ty in req.findall("type"):
                tn = ty.get("name")
                if bad:
                    ext_disallowed_types.add(tn)
                else:
                    ext_allowed_types.add(tn)
    # Remove any type/cmd also required by an allowed extension or core
    for feat in root.findall("./feature"):
        if "vulkan" not in feat.get("api", "vulkan").split(","):
            for req in feat.findall("require"):
                for cmd in req.findall("command"):
                    ext_disallowed_cmds.add(cmd.get("name"))
                for ty in req.findall("type"):
                    ext_disallowed_types.add(ty.get("name"))
            continue
        for req in feat.findall("require"):
            for cmd in req.findall("command"):
                ext_allowed_cmds.add(cmd.get("name"))
            for ty in req.findall("type"):
                ext_allowed_types.add(ty.get("name"))
    ext_disallowed_cmds -= ext_allowed_cmds
    ext_disallowed_types -= ext_allowed_types
    # Exclude VulkanSC-only or beta structs/commands
    for ext in root.findall("./extensions/extension"):
        if ext.get("provisional") == "true":
            for req in ext.findall("require"):
                for cmd in req.findall("command"):
                    ext_disallowed_cmds.add(cmd.get("name"))
                for ty in req.findall("type"):
                    ext_disallowed_types.add(ty.get("name"))

    # Collect structs & unions & aliases
    structs = {}
    unions = set()
    struct_aliases = {}
    struct_extends = {}  # sType -> struct_name
    basetypes = set()
    handles = set()
    enums = set()
    bitmasks = set()
    funcptrs = set()

    for t in root.findall("./types/type"):
        if not is_valid_api(t):
            continue
        cat = t.get("category")
        name = t.get("name")
        if t.get("alias"):
            if cat == "struct":
                struct_aliases[name] = t.get("alias")
            continue
        if cat == "struct" and name:
            if name in ext_disallowed_types or name in SKIP_STRUCTS:
                continue
            members = []
            stype_val = None
            has_pnext = False
            for m in t.findall("member"):
                if not is_valid_api(m):
                    continue
                pm = parse_member(m)
                if not pm:
                    continue
                if pm["name"] == "sType" and pm["values"]:
                    stype_val = pm["values"].split(",")[0].strip()
                if pm["name"] == "pNext":
                    has_pnext = True
                members.append(pm)
            structs[name] = {
                "name": name,
                "members": members,
                "stype": stype_val,
                "has_pnext": has_pnext,
                "structextends": t.get("structextends", ""),
                "returnedonly": t.get("returnedonly") == "true",
            }
            if stype_val and stype_val.startswith("VK_STRUCTURE_TYPE_"):
                struct_extends[stype_val] = name
        elif cat == "union" and name:
            unions.add(name)
        elif cat == "basetype":
            nm = t.find("name")
            if nm is not None:
                basetypes.add(nm.text.strip())
        elif cat == "handle":
            nm = t.find("name")
            if nm is not None:
                handles.add(nm.text.strip())
        elif cat == "enum" and name:
            enums.add(name)
        elif cat == "bitmask":
            nm = t.find("name")
            if nm is not None:
                bitmasks.add(nm.text.strip())
        elif cat == "funcpointer":
            nm = t.find("name")
            if nm is not None:
                funcptrs.add(nm.text.strip())

    # Resolve struct alias helper
    def real_struct(name):
        seen = set()
        while name in struct_aliases and name not in seen:
            seen.add(name)
            name = struct_aliases[name]
        return name

    # Check if a struct has any pointer fields (other than pNext)
    struct_has_ptr_cache = {}
    def struct_has_ptrs(sname, visiting=None):
        sname = real_struct(sname)
        if sname in struct_has_ptr_cache:
            return struct_has_ptr_cache[sname]
        if sname not in structs:
            return False
        if visiting is None:
            visiting = set()
        if sname in visiting:
            return False
        visiting.add(sname)
        res = False
        for m in structs[sname]["members"]:
            if m["name"] == "pNext":
                res = True
                break
            if m["ptr_depth"] > 0:
                res = True
                break
            if m["type"] in structs or real_struct(m["type"]) in structs:
                if struct_has_ptrs(m["type"], visiting):
                    res = True
                    break
        visiting.remove(sname)
        struct_has_ptr_cache[sname] = res
        return res

    # Parse commands from vk.xml
    xml_cmds = {}
    cmd_aliases = {}
    for c in root.findall("./commands/command"):
        if not is_valid_api(c):
            continue
        alias = c.get("alias")
        name = c.get("name")
        if alias and name:
            cmd_aliases[name] = alias
            continue
        proto = c.find("proto")
        if proto is None:
            continue
        cname = proto.find("name").text.strip()
        ret_type = proto.find("type").text.strip()
        params = []
        for p in c.findall("param"):
            if not is_valid_api(p):
                continue
            pm = parse_member(p)
            if pm:
                params.append(pm)
        xml_cmds[cname] = {
            "name": cname,
            "ret": ret_type,
            "params": params,
        }

    # Parse vk_thunk_entrypoints.txt (plain vk* names, or fallback header declarations)
    ep_text = Path(args.entrypoints).read_text()
    plain_eps = [
        ln.strip()
        for ln in ep_text.splitlines()
        if ln.strip().startswith("vk") and not ln.strip().startswith("#")
    ]
    if plain_eps:
        nvk_eps = sorted(set(plain_eps))
    else:
        nvk_eps = sorted(set(
            "vk" + e for e in re.findall(
                r"VKAPI_ATTR\s+[^\n]+\s+VKAPI_CALL\s+nvk_([A-Za-z0-9_]+)\s*\(", ep_text
            )
        ))

    # Decide which commands to generate
    def is_cmd_supported(cname):
        if cname in HANDWRITTEN_CMDS:
            return False
        if cname in ext_disallowed_cmds:
            return False
        if cname not in (
            "vkGetPhysicalDeviceExternalSemaphoreProperties",
            "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR",
            "vkGetPhysicalDeviceExternalBufferProperties",
            "vkGetPhysicalDeviceExternalBufferPropertiesKHR",
            "vkGetPhysicalDeviceExternalFenceProperties",
            "vkGetPhysicalDeviceExternalFencePropertiesKHR",
        ) and any(s in cname for s in SKIP_SUBSTRINGS):
            return False
        real = cmd_aliases.get(cname, cname)
        if real not in xml_cmds:
            return False
        c = xml_cmds[real]
        if not c["params"]:
            return False
        first_ty = c["params"][0]["type"]
        if first_ty not in DISPATCHABLE_TYPES:
            return False
        if c["ret"] not in ("void", "VkResult", "VkBool32", "VkDeviceAddress", "VkDeviceSize", "uint64_t", "uint32_t"):
            return False
        # Verify param types are serializable
        for p in c["params"]:
            pt = p["type"]
            if pt in funcptrs:
                return False
            if pt in SKIP_STRUCTS and pt != "VkAllocationCallbacks":
                return False
            if pt in ext_disallowed_types:
                return False
            if pt == "void" and p["ptr_depth"] >= 2:
                return False
            if p["ptr_depth"] >= 2 and not (pt == "char" or real_struct(pt) in structs or pt in handles or pt == "uint32_t"):
                return False
        return True

    # Classify safe simple vs array/struct commands
    def is_struct_serializable(sname):
        sname = real_struct(sname)
        if sname not in structs:
            return False
        s = structs[sname]
        for m in s["members"]:
            mt = m["type"]
            if mt in funcptrs:
                return False
            if mt in ext_disallowed_types:
                return False
            if mt in unions and mt not in POD_UNIONS and m["ptr_depth"] > 0:
                # Special known union pointer fields inside VkDescriptorDataEXT, VkAccelerationStructureGeometryDataKHR, VkDeviceOrHostAddressKHR
                if sname not in ("VkAccelerationStructureGeometryKHR",):
                    return False
        return True

    gen_cmds = []
    skipped = []
    for cname in nvk_eps:
        if cname in HANDWRITTEN_CMDS:
            continue
        if not is_cmd_supported(cname):
            skipped.append(cname)
            continue
        real = cmd_aliases.get(cname, cname)
        c = xml_cmds[real]
        # Skip commands taking unserializable pointer params or exotic unions
        ok = True
        for p in c["params"]:
            if p["name"] == "pAllocator":
                continue
            pt = real_struct(p["type"])
            if p["ptr_depth"] > 0 and pt in unions and pt not in POD_UNIONS:
                ok = False
                break
            if p["ptr_depth"] > 0 and p["type"] in SKIP_STRUCTS:
                ok = False
                break
            # Skip non-const pointer-to-pointer output params except well-known ones
            if p["ptr_depth"] >= 2 and not p["is_const"] and not p["is_const_ptr"]:
                ok = False
                break
        if not ok:
            skipped.append(cname)
            continue
        gen_cmds.append(cname)

    # Specifically ensure key Metro / DX12 / VKD3D-Proton commands are included
    must_have = [
        "vkCmdBindPipeline", "vkCmdBindDescriptorBuffersEXT",
        "vkCmdSetDescriptorBufferOffsetsEXT", "vkCmdBindDescriptorSets",
        "vkCmdPushConstants", "vkCmdBeginRendering", "vkCmdEndRendering",
        "vkCmdPipelineBarrier2", "vkCmdPipelineBarrier", "vkCmdDraw",
        "vkCmdDrawIndexed", "vkCmdDrawIndirect", "vkCmdDrawIndexedIndirect",
        "vkCmdDrawIndexedIndirectCount", "vkCmdDispatch", "vkCmdDispatchIndirect",
        "vkCmdCopyBuffer2", "vkCmdCopyBufferToImage2", "vkCmdCopyImageToBuffer2",
        "vkCmdCopyImage2", "vkCmdBlitImage2", "vkCmdFillBuffer", "vkCmdUpdateBuffer",
        "vkCmdClearColorImage", "vkCmdClearDepthStencilImage", "vkCmdClearAttachments",
        "vkGetPhysicalDeviceExternalSemaphoreProperties",
        "vkGetRayTracingShaderGroupStackSizeKHR",
        "vkCmdBindIndexBuffer", "vkCmdBindIndexBuffer2KHR", "vkCmdBindVertexBuffers",
        "vkCmdBindVertexBuffers2", "vkCmdSetViewport", "vkCmdSetViewportWithCount",
        "vkCmdSetScissor", "vkCmdSetScissorWithCount", "vkCmdResetQueryPool",
        "vkCmdBeginQuery", "vkCmdEndQuery", "vkCmdWriteTimestamp2",
        "vkCmdBuildAccelerationStructuresKHR", "vkCmdTraceRaysKHR",
        "vkCmdTraceRaysIndirectKHR", "vkCmdTraceRaysIndirect2KHR",
        "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
        "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV",
        "vkCreateBuffer", "vkDestroyBuffer", "vkCreateImage", "vkDestroyImage",
        "vkCreateShaderModule", "vkDestroyShaderModule",
        "vkCreateGraphicsPipelines", "vkCreateComputePipelines",
        "vkCreateRayTracingPipelinesKHR", "vkDestroyPipeline",
        "vkCreatePipelineLayout", "vkDestroyPipelineLayout",
        "vkCreateDescriptorSetLayout", "vkDestroyDescriptorSetLayout",
        "vkCreateDescriptorPool", "vkDestroyDescriptorPool",
        "vkAllocateDescriptorSets", "vkFreeDescriptorSets", "vkUpdateDescriptorSets",
        "vkCreateFence", "vkDestroyFence", "vkResetFences",
        "vkGetFenceStatus", "vkCreateQueryPool", "vkDestroyQueryPool",
        "vkGetQueryPoolResults", "vkGetPhysicalDeviceFeatures",
        "vkGetPhysicalDeviceFeatures2", "vkGetPhysicalDeviceProperties",
        "vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceMemoryProperties",
        "vkGetPhysicalDeviceMemoryProperties2",
        "vkGetPhysicalDeviceQueueFamilyProperties",
        "vkGetPhysicalDeviceQueueFamilyProperties2",
        "vkGetPhysicalDeviceFormatProperties2",
        "vkGetPhysicalDeviceImageFormatProperties2",
        "vkGetImageMemoryRequirements", "vkGetImageMemoryRequirements2",
        "vkGetBufferMemoryRequirements", "vkGetBufferMemoryRequirements2",
        "vkGetDeviceImageMemoryRequirements", "vkGetDeviceBufferMemoryRequirements",
        "vkGetAccelerationStructureBuildSizesKHR",
        "vkCreateAccelerationStructureKHR", "vkDestroyAccelerationStructureKHR",
        "vkGetDescriptorSetLayoutSizeEXT", "vkGetDescriptorSetLayoutBindingOffsetEXT",
        "vkGetPhysicalDeviceDisplayPropertiesKHR",
        "vkGetPhysicalDeviceDisplayPlanePropertiesKHR",
        "vkGetDisplayPlaneSupportedDisplaysKHR",
        "vkGetDisplayModePropertiesKHR",
        "vkCreateDisplayModeKHR",
        "vkGetDisplayPlaneCapabilitiesKHR",
        "vkCreateDisplayPlaneSurfaceKHR",
        "vkGetRayTracingShaderGroupHandlesKHR",
    ]
    gen_set = set(gen_cmds)
    missing_must = [m for m in must_have if m not in gen_set]
    if missing_must:
        print("ERROR: missing must-have commands:", missing_must, file=sys.stderr)
        sys.exit(1)

    # Collect all reachable structs (including pNext extensions!)
    reachable_structs = set()
    queue = []
    def add_struct(sname):
        sname = real_struct(sname)
        if sname in structs and sname not in reachable_structs:
            reachable_structs.add(sname)
            queue.append(sname)

    for cname in gen_cmds:
        c = xml_cmds[cmd_aliases.get(cname, cname)]
        for p in c["params"]:
            add_struct(p["type"])

    for sn in (
        "VkInstanceCreateInfo", "VkDeviceCreateInfo", "VkMemoryAllocateInfo",
        "VkMemoryMapInfo", "VkMemoryUnmapInfo",
        "VkSubmitInfo", "VkSubmitInfo2", "VkImageViewCreateInfo",
        "VkSamplerCreateInfo", "VkSemaphoreCreateInfo", "VkSemaphoreWaitInfo",
        "VkBufferDeviceAddressInfo", "VkAccelerationStructureDeviceAddressInfoKHR",
        "VkBindBufferMemoryInfo",
        "VkIndirectCommandsPushConstantTokenEXT",
        "VkIndirectCommandsVertexBufferTokenEXT",
        "VkIndirectCommandsIndexBufferTokenEXT",
        "VkIndirectCommandsExecutionSetTokenEXT",
        "VkIndirectExecutionSetPipelineInfoEXT",
        "VkIndirectExecutionSetShaderInfoEXT",
        "VkIndirectExecutionSetShaderLayoutInfoEXT",
        "VkGeneratedCommandsPipelineInfoEXT",
        "VkGeneratedCommandsShaderInfoEXT",
        "VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT",
        "VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT",
    ):
        add_struct(sn)

    # Transitive closure over both member structs and all serializable structextends
    # (automatically captures VkFormatProperties3, VkExternalImageFormatProperties,
    # VkDescriptorSetVariableDescriptorCountLayoutSupport, etc.).
    ext_by_target = {}
    for sname, s in structs.items():
        if s["stype"] and s["structextends"] and sname not in ext_disallowed_types:
            for tgt in s["structextends"].split(","):
                tgt = real_struct(tgt.strip())
                if tgt:
                    ext_by_target.setdefault(tgt, []).append(sname)

    while queue:
        sn = queue.pop()
        for m in structs[sn]["members"]:
            if m["type"] in structs or real_struct(m["type"]) in structs:
                add_struct(m["type"])
        for ext_sn in ext_by_target.get(sn, ()):
            add_struct(ext_sn)

    # Helper: convert len expression to valid C expression with given prefix
    def c_len_expr(m, obj_expr, param_names, fallback="1"):
        l = m["len"]
        if not l:
            return fallback
        if l == "null-terminated":
            return "THUNK_STRLEN"
        first = l.split(",")[0].strip()
        if first in ("null-terminated", ""):
            return fallback
        # Handle simple division/math like "latexmath:..." skipped earlier or "a / b"
        if "latexmath" in first or "\\" in first:
            return fallback
        # Replace identifier referencing struct member or param (never after '.' or '->')
        toks = re.split(r"(\W+)", first)
        out = []
        prev_sep = ""
        for tk in toks:
            if not tk:
                continue
            if tk[0].isalpha() and tk in param_names and not prev_sep.endswith((".", "->")):
                out.append(obj_expr + tk)
            elif tk == "ceil":
                return fallback
            else:
                out.append(tk)
            if not tk[0].isalnum() and tk[0] != "_":
                prev_sep = tk
            else:
                prev_sep = ""
        return "".join(out)

    # Determine dispatch class
    def cmd_route(cname):
        c = xml_cmds[cmd_aliases.get(cname, cname)]
        if cname == "vkBeginCommandBuffer" or (c["ret"] == "void" and cname.startswith("vkCmd")):
            return "CMD_RING"
        if c["ret"] == "void" and cname in ASYNC_CTRL_RING_CMDS:
            return "CTRL_RING"
        return "SYNC_RPC"

    # ---- Emit gen_vk_thunk_ops.h ----
    ops_lines = [
        "/* Generated by gen_vk_thunk.py — do not edit manually. */",
        "#ifndef GEN_VK_THUNK_OPS_H",
        "#define GEN_VK_THUNK_OPS_H 1",
        "#include <stdint.h>",
        "enum vk_thunk_fn_op {",
        "   VK_THUNK_FN_NONE = 0,",
    ]
    for i, cname in enumerate(gen_cmds, start=1):
        ops_lines.append(f"   VK_THUNK_FN_{cname} = {i},")
    ops_lines.append(f"   VK_THUNK_FN_COUNT = {len(gen_cmds) + 1}")
    ops_lines.append("};")
    ops_lines.append("#endif")
    (out_dir / "gen_vk_thunk_ops.h").write_text("\n".join(ops_lines) + "\n")

    # ---- Emit gen_vk_thunk_structs.h ----
    # Handles recursive deep pack/reloc/unpack of Vulkan structs + pNext chains.
    st_lines = [
        "/* Generated by gen_vk_thunk.py — do not edit manually. */",
        "#ifndef GEN_VK_THUNK_STRUCTS_H",
        "#define GEN_VK_THUNK_STRUCTS_H 1",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <vulkan/vulkan.h>",
        "#include <vulkan/vulkan_metal.h>",
        "",
        "struct thunk_buf {",
        "   uint8_t *data;",
        "   size_t   len;",
        "   size_t   cap;",
        "   bool     heap;",
        "   bool     oom;",
        "};",
        "",
        "static inline void thunk_buf_init_stack(struct thunk_buf *b, uint8_t *mem, size_t cap) {",
        "   b->data = mem; b->len = 0; b->cap = cap; b->heap = false; b->oom = false;",
        "}",
        "static inline void thunk_buf_fini(struct thunk_buf *b) {",
        "   if (b->heap) free(b->data);",
        "   b->data = NULL; b->len = 0; b->cap = 0; b->heap = false;",
        "}",
        "static inline size_t thunk_buf_reserve(struct thunk_buf *b, size_t sz, size_t align) {",
        "   if (b->oom) return 0;",
        "   if (align < 8) align = 8;",
        "   size_t off = (b->len + align - 1) & ~(align - 1);",
        "   size_t need = off + sz;",
        "   if (need < off) { b->oom = true; return 0; }",
        "   if (need > b->cap) {",
        "      size_t ncap = b->cap ? b->cap * 2 : 4096;",
        "      while (ncap < need) { if (ncap > (1ULL << 30)) { b->oom = true; return 0; } ncap *= 2; }",
        "      uint8_t *np = b->heap ? realloc(b->data, ncap) : malloc(ncap);",
        "      if (!np) { b->oom = true; return 0; }",
        "      if (!b->heap && b->len > 0) memcpy(np, b->data, b->len);",
        "      b->data = np; b->cap = ncap; b->heap = true;",
        "   }",
        "   if (off > b->len) memset(b->data + b->len, 0, off - b->len);",
        "   if (sz > 0) memset(b->data + off, 0, sz);",
        "   b->len = need;",
        "   return off + 1; /* 1-based offset; 0 == NULL */",
        "}",
        "static inline size_t thunk_pack_bytes(struct thunk_buf *b, const void *src, size_t sz) {",
        "   if (!src || sz == 0) return 0;",
        "   size_t r = thunk_buf_reserve(b, sz, 8);",
        "   if (!r) return 0;",
        "   memcpy(b->data + (r - 1), src, sz);",
        "   return r;",
        "}",
        "static inline size_t thunk_pack_cstr(struct thunk_buf *b, const char *s) {",
        "   if (!s) return 0;",
        "   return thunk_pack_bytes(b, s, strlen(s) + 1);",
        "}",
        "static inline size_t thunk_pack_cstr_arr(struct thunk_buf *b, const char *const *arr, size_t n) {",
        "   if (!arr || n == 0) return 0;",
        "   size_t roff = thunk_buf_reserve(b, n * sizeof(uint64_t), 8);",
        "   if (!roff) return 0;",
        "   for (size_t i = 0; i < n; i++) {",
        "      size_t s = thunk_pack_cstr(b, arr[i]);",
        "      uint64_t v = (uint64_t)s;",
        "      memcpy(b->data + (roff - 1) + i * sizeof(uint64_t), &v, sizeof(v));",
        "   }",
        "   return roff;",
        "}",
        "static inline bool thunk_reloc_ptr(uint8_t *base, size_t total, void **pp, size_t bytes) {",
        "   uintptr_t enc = (uintptr_t)(*pp);",
        "   if (enc == 0) return true;",
        "   size_t off = (size_t)(enc - 1);",
        "   if (off > total || bytes > total - off) { *pp = NULL; return false; }",
        "   *pp = base + off;",
        "   return true;",
        "}",
        "static inline bool thunk_reloc_cstr(uint8_t *base, size_t total, const char **pp) {",
        "   void *p = (void *)(*pp);",
        "   if (!thunk_reloc_ptr(base, total, &p, 1)) return false;",
        "   if (!p) { *pp = NULL; return true; }",
        "   size_t off = (uintptr_t)p - (uintptr_t)base;",
        "   if (!memchr(p, 0, total - off)) { *pp = NULL; return false; }",
        "   *pp = (const char *)p;",
        "   return true;",
        "}",
        "static inline bool thunk_reloc_cstr_arr(uint8_t *base, size_t total, const char *const **pp, size_t n) {",
        "   void *p = (void *)(*pp);",
        "   if (!thunk_reloc_ptr(base, total, &p, n * sizeof(uint64_t))) return false;",
        "   if (!p) { *pp = NULL; return true; }",
        "   const char **arr = (const char **)p;",
        "   for (size_t i = 0; i < n; i++) {",
        "      if (!thunk_reloc_cstr(base, total, &arr[i])) return false;",
        "   }",
        "   *pp = (const char *const *)arr;",
        "   return true;",
        "}",
        "",
        "/* Output pNext node capture list for restoring caller pNext pointers */",
        "struct thunk_out_node {",
        "   void       *caller_ptr;",
        "   void       *caller_pnext;   /* kind==0: original pNext; kind==1: &((sn*)s)->mn */",
        "   size_t      size;           /* kind==0: sizeof(sn); kind==1: capacity bytes */",
        "   size_t      arena_off;      /* 1-based offset in serialized arena */",
        "   size_t      elem_size;      /* kind==1: sizeof(mt) */",
        "   const void *cnt_caller_ptr; /* kind==1: &((sn*)s)->cnt_member */",
        "   uint8_t     kind;           /* 0=struct, 1=embedded output array */",
        "   bool        has_pnext;",
        "};",
        "struct thunk_out_list {",
        "   struct thunk_out_node *nodes;",
        "   size_t len, cap;",
        "   bool heap;",
        "};",
        "static inline void thunk_out_list_init(struct thunk_out_list *l, struct thunk_out_node *st, size_t cap) {",
        "   l->nodes = st; l->len = 0; l->cap = cap; l->heap = false;",
        "}",
        "static inline void thunk_out_list_fini(struct thunk_out_list *l) {",
        "   if (l->heap) free(l->nodes);",
        "   l->nodes = NULL; l->len = 0; l->cap = 0; l->heap = false;",
        "}",
        "static inline void thunk_out_list_push(struct thunk_out_list *l, void *cp, void *cpn, size_t sz, size_t aoff, bool has_pnext) {",
        "   if (l->len == l->cap) {",
        "      size_t ncap = l->cap ? l->cap * 2 : 32;",
        "      struct thunk_out_node *np = l->heap ? realloc(l->nodes, ncap * sizeof(*np)) : malloc(ncap * sizeof(*np));",
        "      if (!np) return;",
        "      if (!l->heap && l->len > 0) memcpy(np, l->nodes, l->len * sizeof(*np));",
        "      l->nodes = np; l->cap = ncap; l->heap = true;",
        "   }",
        "   l->nodes[l->len++] = (struct thunk_out_node){ cp, cpn, sz, aoff, 0, NULL, 0, has_pnext };",
        "}",
        "static inline void thunk_out_list_push_arr(struct thunk_out_list *l, void *orig_arr, void *field_ptr, size_t cap_bytes, size_t aoff, size_t elem_sz, const void *cnt_ptr) {",
        "   if (l->len == l->cap) {",
        "      size_t ncap = l->cap ? l->cap * 2 : 32;",
        "      struct thunk_out_node *np = l->heap ? realloc(l->nodes, ncap * sizeof(*np)) : malloc(ncap * sizeof(*np));",
        "      if (!np) return;",
        "      if (!l->heap && l->len > 0) memcpy(np, l->nodes, l->len * sizeof(*np));",
        "      l->nodes = np; l->cap = ncap; l->heap = true;",
        "   }",
        "   l->nodes[l->len++] = (struct thunk_out_node){ orig_arr, field_ptr, cap_bytes, aoff, elem_sz, cnt_ptr, 1, false };",
        "}",
        "",
        "static inline size_t thunk_pack_pnext(struct thunk_buf *b, const void *pnext, struct thunk_out_list *ol);",
        "static inline bool thunk_reloc_pnext(uint8_t *base, size_t total, void **ppnext);",
        "static inline void thunk_unpack_pnext_list(const uint8_t *resp, size_t resp_len, const struct thunk_out_list *ol) {",
        "   for (size_t i = 0; i < ol->len; i++) {",
        "      const struct thunk_out_node *n = &ol->nodes[i];",
        "      if (n->kind == 1) {",
        "         if (n->caller_pnext) memcpy(n->caller_pnext, &n->caller_ptr, sizeof(void *));",
        "         if (n->caller_ptr && n->arena_off > 0 && n->size > 0) {",
        "            size_t off = n->arena_off - 1;",
        "            size_t copy_bytes = n->size;",
        "            if (n->cnt_caller_ptr && n->elem_size > 0) {",
        "               uint32_t srv_cnt = 0; memcpy(&srv_cnt, n->cnt_caller_ptr, sizeof(srv_cnt));",
        "               size_t want = (size_t)srv_cnt * n->elem_size;",
        "               if (want < copy_bytes) copy_bytes = want;",
        "            }",
        "            if (off <= resp_len && copy_bytes <= resp_len - off && copy_bytes > 0)",
        "               memcpy(n->caller_ptr, resp + off, copy_bytes);",
        "         }",
        "         continue;",
        "      }",
        "      if (n->arena_off == 0) continue;",
        "      size_t off = n->arena_off - 1;",
        "      if (off <= resp_len && n->size <= resp_len - off) {",
        "         memcpy(n->caller_ptr, resp + off, n->size);",
        "         if (n->has_pnext)",
        "            ((VkBaseOutStructure *)n->caller_ptr)->pNext = (VkBaseOutStructure *)n->caller_pnext;",
        "      }",
        "   }",
        "}",
        "",
    ]

    # Forward declare pack_inline/pack/reloc for reachable structs
    sorted_structs = sorted(reachable_structs)
    for sn in sorted_structs:
        st_lines.append(f"static inline void thunk_pack_inline_{sn}(struct thunk_buf *b, size_t base_off, const {sn} *s, struct thunk_out_list *ol);")
        st_lines.append(f"static inline size_t thunk_pack_{sn}(struct thunk_buf *b, const {sn} *s, struct thunk_out_list *ol);")
        st_lines.append(f"static inline bool thunk_reloc_{sn}(uint8_t *base, size_t total, {sn} *s);")
    st_lines.append("")

    # Build helper to serialize one field inside a struct
    def emit_struct_body_pack(sn):
        s = structs[sn]
        mnames = {m["name"] for m in s["members"]}
        has_pn = "true" if s["has_pnext"] else "false"
        pn_expr = "(void *)(s->pNext)" if s["has_pnext"] else "NULL"
        lines = []
        lines.append(f"static inline void thunk_pack_inline_{sn}(struct thunk_buf *b, size_t base_off, const {sn} *s, struct thunk_out_list *ol) {{")
        lines.append(f"   if (!s || b->oom) return;")
        lines.append(f"   memcpy(b->data + base_off, s, sizeof({sn}));")
        lines.append(f"   if (ol) thunk_out_list_push(ol, (void *)s, {pn_expr}, sizeof({sn}), base_off + 1, {has_pn});")
        for m in s["members"]:
            mn = m["name"]
            mt = m["type"]
            if mn == "pNext":
                lines.append(f"   {{ size_t pn = thunk_pack_pnext(b, s->pNext, ol); uint64_t enc = (uint64_t)pn; memcpy(b->data + base_off + offsetof({sn}, pNext), &enc, sizeof(enc)); }}")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pImageInfo":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || s->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || s->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || s->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {")
                lines.append("      if (s->pImageInfo && s->descriptorCount > 0) { size_t _ao = thunk_buf_reserve(b, (size_t)s->descriptorCount * sizeof(VkDescriptorImageInfo), _Alignof(VkDescriptorImageInfo)); if (_ao) memcpy(b->data + (_ao - 1), s->pImageInfo, (size_t)s->descriptorCount * sizeof(VkDescriptorImageInfo)); uint64_t u = _ao; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pImageInfo), &u, 8); }")
                lines.append("      else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pImageInfo), &u, 8); }")
                lines.append("   } else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pImageInfo), &u, 8); }")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pBufferInfo":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {")
                lines.append("      if (s->pBufferInfo && s->descriptorCount > 0) { size_t _ao = thunk_buf_reserve(b, (size_t)s->descriptorCount * sizeof(VkDescriptorBufferInfo), _Alignof(VkDescriptorBufferInfo)); if (_ao) memcpy(b->data + (_ao - 1), s->pBufferInfo, (size_t)s->descriptorCount * sizeof(VkDescriptorBufferInfo)); uint64_t u = _ao; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pBufferInfo), &u, 8); }")
                lines.append("      else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pBufferInfo), &u, 8); }")
                lines.append("   } else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pBufferInfo), &u, 8); }")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pTexelBufferView":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {")
                lines.append("      size_t _ao = (s->pTexelBufferView && s->descriptorCount > 0) ? thunk_pack_bytes(b, s->pTexelBufferView, (size_t)s->descriptorCount * sizeof(VkBufferView)) : 0;")
                lines.append("      uint64_t u = _ao; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pTexelBufferView), &u, 8);")
                lines.append("   } else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkWriteDescriptorSet, pTexelBufferView), &u, 8); }")
                continue
            if sn == "VkCuLaunchInfoNVX" and mn == "pParams":
                lines.append("   { uint64_t u = 0; uint32_t z = 0; memcpy(b->data + base_off + offsetof(VkCuLaunchInfoNVX, pParams), &u, 8); memcpy(b->data + base_off + offsetof(VkCuLaunchInfoNVX, paramCount), &z, 4); }")
                continue
            if sn == "VkCuLaunchInfoNVX" and mn == "pExtras":
                lines.append("   { uint64_t _eo = 0; uint32_t _ec = 0;")
                lines.append("     if (s->extraCount > 0 && s->pExtras) {")
                lines.append("        const void *const *_ex = s->pExtras; const void *_pbuf = NULL; uint32_t _psz = 0;")
                lines.append("        for (uint32_t _ei = 0; _ei < 32 && _ex[_ei] != NULL; ) {")
                lines.append("           if (_ex[_ei] == (const void *)1 && _ei + 1 < 32) { _pbuf = _ex[_ei + 1]; _ei += 2; }")
                lines.append("           else if (_ex[_ei] == (const void *)2 && _ei + 1 < 32 && _ex[_ei + 1]) { memcpy(&_psz, _ex[_ei + 1], sizeof(_psz)); _ei += 2; }")
                lines.append("           else { _ei++; }")
                lines.append("        }")
                lines.append("        if (_pbuf && _psz > 0 && _psz <= (1U << 20)) {")
                lines.append("           size_t _ro = thunk_buf_reserve(b, 6 * sizeof(uint64_t) + _psz, 8);")
                lines.append("           if (_ro) {")
                lines.append("              uint64_t _hdr[6] = { 1ULL, 0ULL, 2ULL, 0ULL, 0ULL, (uint64_t)_psz };")
                lines.append("              memcpy(b->data + (_ro - 1), _hdr, sizeof(_hdr));")
                lines.append("              memcpy(b->data + (_ro - 1) + sizeof(_hdr), _pbuf, _psz);")
                lines.append("              _eo = (uint64_t)_ro; _ec = 1U;")
                lines.append("           }")
                lines.append("        }")
                lines.append("     }")
                lines.append("     memcpy(b->data + base_off + offsetof(VkCuLaunchInfoNVX, pExtras), &_eo, 8);")
                lines.append("     memcpy(b->data + base_off + offsetof(VkCuLaunchInfoNVX, extraCount), &_ec, 4); }")
                continue
            if sn == "VkPushDescriptorSetWithTemplateInfo" and mn == "pData":
                lines.append("#ifdef VK_THUNK_CLIENT_TU")
                lines.append("   { size_t _dsz = thunk_lookup_dut_size(s->descriptorUpdateTemplate); size_t _ao = (s->pData && _dsz > 0) ? thunk_pack_bytes(b, s->pData, _dsz) : 0; uint64_t u = _ao; memcpy(b->data + base_off + offsetof(VkPushDescriptorSetWithTemplateInfo, pData), &u, 8); }")
                lines.append("#else")
                lines.append("   { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkPushDescriptorSetWithTemplateInfo, pData), &u, 8); }")
                lines.append("#endif")
                continue
            if m["fixed_len"] and m["ptr_depth"] == 0:
                if real_struct(mt) in reachable_structs and struct_has_ptrs(mt) and mt not in unions:
                    rt = real_struct(mt)
                    lines.append(f"   for (size_t _fi = 0; _fi < (size_t)({m['fixed_len']}); _fi++) thunk_pack_inline_{rt}(b, base_off + offsetof({sn}, {mn}) + _fi * sizeof({rt}), (const {rt} *)&s->{mn}[_fi], ol);")
                continue
            if m["ptr_depth"] == 0:
                if real_struct(mt) in reachable_structs and struct_has_ptrs(mt):
                    if mn == "geometry" and sn == "VkAccelerationStructureGeometryKHR":
                        lines.append("   if (s->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {")
                        lines.append("      size_t pn = thunk_pack_pnext(b, s->geometry.triangles.pNext, ol); uint64_t enc = pn;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkAccelerationStructureGeometryKHR, geometry.triangles.pNext), &enc, 8);")
                        lines.append("   } else if (s->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {")
                        lines.append("      size_t pn = thunk_pack_pnext(b, s->geometry.aabbs.pNext, ol); uint64_t enc = pn;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkAccelerationStructureGeometryKHR, geometry.aabbs.pNext), &enc, 8);")
                        lines.append("   } else if (s->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {")
                        lines.append("      size_t pn = thunk_pack_pnext(b, s->geometry.instances.pNext, ol); uint64_t enc = pn;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkAccelerationStructureGeometryKHR, geometry.instances.pNext), &enc, 8);")
                        lines.append("   }")
                    elif sn == "VkIndirectCommandsLayoutTokenEXT" and mn == "data":
                        lines.append("   if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_SEQUENCE_INDEX_EXT) {")
                        lines.append("      uint64_t u = s->data.pPushConstant ? thunk_pack_VkIndirectCommandsPushConstantTokenEXT(b, s->data.pPushConstant, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectCommandsLayoutTokenEXT, data), &u, 8);")
                        lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT) {")
                        lines.append("      uint64_t u = s->data.pVertexBuffer ? thunk_pack_VkIndirectCommandsVertexBufferTokenEXT(b, s->data.pVertexBuffer, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectCommandsLayoutTokenEXT, data), &u, 8);")
                        lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT) {")
                        lines.append("      uint64_t u = s->data.pIndexBuffer ? thunk_pack_VkIndirectCommandsIndexBufferTokenEXT(b, s->data.pIndexBuffer, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectCommandsLayoutTokenEXT, data), &u, 8);")
                        lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT) {")
                        lines.append("      uint64_t u = s->data.pExecutionSet ? thunk_pack_VkIndirectCommandsExecutionSetTokenEXT(b, s->data.pExecutionSet, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectCommandsLayoutTokenEXT, data), &u, 8);")
                        lines.append("   } else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkIndirectCommandsLayoutTokenEXT, data), &u, 8); }")
                    elif sn == "VkIndirectExecutionSetCreateInfoEXT" and mn == "info":
                        lines.append("   if (s->type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT) {")
                        lines.append("      uint64_t u = s->info.pPipelineInfo ? thunk_pack_VkIndirectExecutionSetPipelineInfoEXT(b, s->info.pPipelineInfo, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectExecutionSetCreateInfoEXT, info), &u, 8);")
                        lines.append("   } else if (s->type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_SHADER_OBJECTS_EXT) {")
                        lines.append("      uint64_t u = s->info.pShaderInfo ? thunk_pack_VkIndirectExecutionSetShaderInfoEXT(b, s->info.pShaderInfo, NULL) : 0;")
                        lines.append("      memcpy(b->data + base_off + offsetof(VkIndirectExecutionSetCreateInfoEXT, info), &u, 8);")
                        lines.append("   } else { uint64_t u = 0; memcpy(b->data + base_off + offsetof(VkIndirectExecutionSetCreateInfoEXT, info), &u, 8); }")
                    elif sn == "VkPhysicalDeviceLayeredApiVulkanPropertiesKHR" and mn == "properties":
                        lines.append("   { VkPhysicalDeviceProperties2 *_p2 = (VkPhysicalDeviceProperties2 *)(b->data + base_off + offsetof(VkPhysicalDeviceLayeredApiVulkanPropertiesKHR, properties)); memset(_p2, 0, sizeof(*_p2)); _p2->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2; }")
                    elif not (mt in unions):
                        rt = real_struct(mt)
                        rt_stype = structs[rt]["stype"]
                        if rt_stype:
                            lines.append(f"   if ((uint32_t)s->{mn}.sType == (uint32_t){rt_stype}) {{ thunk_pack_inline_{rt}(b, base_off + offsetof({sn}, {mn}), (const {rt} *)&s->{mn}, ol); }} else {{ memset(b->data + base_off + offsetof({sn}, {mn}), 0, sizeof({rt})); }}")
                        else:
                            lines.append(f"   thunk_pack_inline_{rt}(b, base_off + offsetof({sn}, {mn}), (const {rt} *)&s->{mn}, ol);")
                continue
            if m["ptr_depth"] == 1:
                if mt == "char":
                    lines.append(f"   {{ size_t enc = thunk_pack_cstr(b, s->{mn}); uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                elif mt == "void":
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    if cnt != "0" and cnt != "THUNK_STRLEN":
                        lines.append(f"   {{ size_t enc = s->{mn} ? thunk_pack_bytes(b, s->{mn}, (size_t)({cnt})) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    else:
                        lines.append(f"   {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                elif real_struct(mt) in reachable_structs:
                    rt = real_struct(mt)
                    cnt = c_len_expr(m, "s->", mnames, "1")
                    if cnt == "THUNK_STRLEN" or cnt == "0":
                        cnt = "1"
                    if cnt == "1":
                        lines.append(f"   {{ size_t enc = s->{mn} ? thunk_pack_{rt}(b, (const {rt} *)s->{mn}, ol) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    else:
                        lines.append(f"   if (s->{mn} && ({cnt}) > 0) {{")
                        lines.append(f"      size_t _n = (size_t)({cnt});")
                        lines.append(f"      size_t _ao = thunk_buf_reserve(b, _n * sizeof({rt}), _Alignof({rt}));")
                        lines.append(f"      if (_ao) {{")
                        if struct_has_ptrs(rt):
                            lines.append(f"         for (size_t _i = 0; _i < _n; _i++) thunk_pack_inline_{rt}(b, (_ao - 1) + _i * sizeof({rt}), (const {rt} *)&s->{mn}[_i], ol);")
                        else:
                            lines.append(f"         memcpy(b->data + (_ao - 1), s->{mn}, _n * sizeof({rt}));")
                        lines.append(f"      }}")
                        if not m["is_const"] and m["len"] and m["len"].split(",")[0].strip() in mnames:
                            cfield = m["len"].split(",")[0].strip()
                            lines.append(f"      if (ol) thunk_out_list_push_arr(ol, (void *)s->{mn}, (void *)&s->{mn}, _n * sizeof({rt}), _ao, sizeof({rt}), &s->{cfield});")
                        lines.append(f"      uint64_t u = _ao; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8);")
                        lines.append(f"   }} else {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                elif mt in unions and mt not in POD_UNIONS:
                    lines.append(f"   {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                else:
                    cnt = c_len_expr(m, "s->", mnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"):
                        cnt = "1"
                    if sn == "VkDescriptorSetLayoutBinding" and mn == "pImmutableSamplers":
                        lines.append(f"   {{ size_t enc = (s->pImmutableSamplers && s->descriptorCount > 0) ? thunk_pack_bytes(b, s->pImmutableSamplers, (size_t)s->descriptorCount * sizeof(VkSampler)) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    elif sn == "VkPipelineViewportStateCreateInfo" and mn in ("pViewports", "pScissors"):
                        cnt = "s->viewportCount" if mn == "pViewports" else "s->scissorCount"
                        lines.append(f"   {{ size_t enc = (s->{mn} && ({cnt}) > 0) ? thunk_pack_bytes(b, s->{mn}, (size_t)({cnt}) * sizeof({mt})) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    elif sn == "VkShaderModuleCreateInfo" and mn == "pCode":
                        lines.append(f"   {{ size_t enc = (s->pCode && s->codeSize > 0) ? thunk_pack_bytes(b, s->pCode, s->codeSize) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    elif sn == "VkSubpassDescription" and mn in ("pInputAttachments", "pColorAttachments", "pResolveAttachments", "pPreserveAttachments"):
                        c_expr = "s->inputAttachmentCount" if mn == "pInputAttachments" else ("s->preserveAttachmentCount" if mn == "pPreserveAttachments" else "s->colorAttachmentCount")
                        lines.append(f"   {{ size_t enc = (s->{mn} && ({c_expr}) > 0) ? thunk_pack_bytes(b, s->{mn}, (size_t)({c_expr}) * sizeof({mt})) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    elif not m["is_const"] and m["len"] and m["len"].split(",")[0].strip() in mnames:
                        cfield = m["len"].split(",")[0].strip()
                        lines.append(f"   if (s->{mn} && ({cnt}) > 0) {{ size_t _n = (size_t)({cnt}); size_t enc = thunk_pack_bytes(b, s->{mn}, _n * sizeof({mt})); if (ol) thunk_out_list_push_arr(ol, (void *)s->{mn}, (void *)&s->{mn}, _n * sizeof({mt}), enc, sizeof({mt}), &s->{cfield}); uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }} else {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    else:
                        lines.append(f"   {{ size_t enc = (s->{mn} && ({cnt}) > 0) ? thunk_pack_bytes(b, s->{mn}, (size_t)({cnt}) * sizeof({mt})) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
            elif m["ptr_depth"] == 2:
                if mt == "char":
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    lines.append(f"   {{ size_t enc = (s->{mn} && ({cnt}) > 0) ? thunk_pack_cstr_arr(b, s->{mn}, (size_t)({cnt})) : 0; uint64_t u = enc; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                elif real_struct(mt) in reachable_structs:
                    rt = real_struct(mt)
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    if cnt in ("THUNK_STRLEN", "0"):
                        lines.append(f"   {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                    else:
                        lines.append(f"   if (s->{mn} && ({cnt}) > 0) {{")
                        lines.append(f"      size_t _n = (size_t)({cnt});")
                        lines.append(f"      size_t _pa = thunk_buf_reserve(b, _n * sizeof(uint64_t), 8);")
                        lines.append(f"      if (_pa) {{")
                        lines.append(f"         for (size_t _i = 0; _i < _n; _i++) {{")
                        lines.append(f"            size_t _eo = s->{mn}[_i] ? thunk_pack_{rt}(b, (const {rt} *)s->{mn}[_i], ol) : 0;")
                        lines.append(f"            uint64_t _ev = _eo; memcpy(b->data + (_pa - 1) + _i * 8, &_ev, 8);")
                        lines.append(f"         }}")
                        lines.append(f"      }}")
                        lines.append(f"      uint64_t u = _pa; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8);")
                        lines.append(f"   }} else {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
                else:
                    lines.append(f"   {{ uint64_t u = 0; memcpy(b->data + base_off + offsetof({sn}, {mn}), &u, 8); }}")
        lines.append("}")
        lines.append(f"static inline size_t thunk_pack_{sn}(struct thunk_buf *b, const {sn} *s, struct thunk_out_list *ol) {{")
        lines.append(f"   if (!s) return 0;")
        lines.append(f"   size_t roff = thunk_buf_reserve(b, sizeof({sn}), _Alignof({sn}));")
        lines.append(f"   if (!roff) return 0;")
        lines.append(f"   thunk_pack_inline_{sn}(b, roff - 1, s, ol);")
        lines.append(f"   return roff;")
        lines.append("}")
        return lines

    def emit_struct_body_reloc(sn):
        s = structs[sn]
        mnames = {m["name"] for m in s["members"]}
        lines = []
        lines.append(f"static inline bool thunk_reloc_{sn}(uint8_t *base, size_t total, {sn} *s) {{")
        lines.append("   if (!s) return true;")
        for m in s["members"]:
            mn = m["name"]
            mt = m["type"]
            if mn == "pNext":
                lines.append("   if (!thunk_reloc_pnext(base, total, (void **)&s->pNext)) return false;")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pImageInfo":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || s->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || s->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || s->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) { if (s->pImageInfo && !thunk_reloc_ptr(base, total, (void **)&s->pImageInfo, (size_t)s->descriptorCount * sizeof(VkDescriptorImageInfo))) return false; } else { s->pImageInfo = NULL; }")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pBufferInfo":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) { if (s->pBufferInfo && !thunk_reloc_ptr(base, total, (void **)&s->pBufferInfo, (size_t)s->descriptorCount * sizeof(VkDescriptorBufferInfo))) return false; } else { s->pBufferInfo = NULL; }")
                continue
            if sn == "VkWriteDescriptorSet" and mn == "pTexelBufferView":
                lines.append("   if (s->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || s->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) { if (s->pTexelBufferView && !thunk_reloc_ptr(base, total, (void **)&s->pTexelBufferView, (size_t)s->descriptorCount * sizeof(VkBufferView))) return false; } else { s->pTexelBufferView = NULL; }")
                continue
            if sn == "VkCuLaunchInfoNVX" and mn == "pParams":
                lines.append("   s->pParams = NULL; s->paramCount = 0;")
                continue
            if sn == "VkCuLaunchInfoNVX" and mn == "pExtras":
                lines.append("   if (s->pExtras) {")
                lines.append("      if (!thunk_reloc_ptr(base, total, (void **)&s->pExtras, 6 * sizeof(uint64_t))) return false;")
                lines.append("      uint64_t *_hdr = (uint64_t *)(uintptr_t)s->pExtras;")
                lines.append("      size_t _off0 = (size_t)((const uint8_t *)_hdr - base);")
                lines.append("      if (_hdr[0] != 1ULL || _hdr[2] != 2ULL || _hdr[4] != 0ULL || _hdr[5] > total - _off0 - 6 * sizeof(uint64_t)) return false;")
                lines.append("      _hdr[1] = (uintptr_t)(_hdr + 6);")
                lines.append("      _hdr[3] = (uintptr_t)&_hdr[5];")
                lines.append("      s->extraCount = 1;")
                lines.append("   } else { s->extraCount = 0; }")
                continue
            if sn == "VkPushDescriptorSetWithTemplateInfo" and mn == "pData":
                lines.append("   if (s->pData) { if (!thunk_reloc_ptr(base, total, (void **)&s->pData, 0)) return false; }")
                continue
            if m["fixed_len"] and m["ptr_depth"] == 0:
                if real_struct(mt) in reachable_structs and struct_has_ptrs(mt) and mt not in unions:
                    rt = real_struct(mt)
                    lines.append(f"   for (size_t _fi = 0; _fi < (size_t)({m['fixed_len']}); _fi++) {{ if (!thunk_reloc_{rt}(base, total, ({rt} *)&s->{mn}[_fi])) return false; }}")
                continue
            if m["ptr_depth"] == 0:
                if mn == "geometry" and sn == "VkAccelerationStructureGeometryKHR":
                    lines.append("   if (s->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) { if (!thunk_reloc_pnext(base, total, (void **)&s->geometry.triangles.pNext)) return false; }")
                    lines.append("   else if (s->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) { if (!thunk_reloc_pnext(base, total, (void **)&s->geometry.aabbs.pNext)) return false; }")
                    lines.append("   else if (s->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) { if (!thunk_reloc_pnext(base, total, (void **)&s->geometry.instances.pNext)) return false; }")
                elif sn == "VkIndirectCommandsLayoutTokenEXT" and mn == "data":
                    lines.append("   if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT || s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_SEQUENCE_INDEX_EXT) {")
                    lines.append("      if (s->data.pPushConstant) { if (!thunk_reloc_ptr(base, total, (void **)&s->data.pPushConstant, sizeof(VkIndirectCommandsPushConstantTokenEXT))) return false; }")
                    lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT) {")
                    lines.append("      if (s->data.pVertexBuffer) { if (!thunk_reloc_ptr(base, total, (void **)&s->data.pVertexBuffer, sizeof(VkIndirectCommandsVertexBufferTokenEXT))) return false; }")
                    lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT) {")
                    lines.append("      if (s->data.pIndexBuffer) { if (!thunk_reloc_ptr(base, total, (void **)&s->data.pIndexBuffer, sizeof(VkIndirectCommandsIndexBufferTokenEXT))) return false; }")
                    lines.append("   } else if (s->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT) {")
                    lines.append("      if (s->data.pExecutionSet) { if (!thunk_reloc_ptr(base, total, (void **)&s->data.pExecutionSet, sizeof(VkIndirectCommandsExecutionSetTokenEXT))) return false; }")
                    lines.append("   } else { memset(&s->data, 0, sizeof(s->data)); }")
                elif sn == "VkIndirectExecutionSetCreateInfoEXT" and mn == "info":
                    lines.append("   if (s->type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT) {")
                    lines.append("      if (s->info.pPipelineInfo) { if (!thunk_reloc_ptr(base, total, (void **)&s->info.pPipelineInfo, sizeof(VkIndirectExecutionSetPipelineInfoEXT))) return false; if (!thunk_reloc_VkIndirectExecutionSetPipelineInfoEXT(base, total, (VkIndirectExecutionSetPipelineInfoEXT *)s->info.pPipelineInfo)) return false; }")
                    lines.append("   } else if (s->type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_SHADER_OBJECTS_EXT) {")
                    lines.append("      if (s->info.pShaderInfo) { if (!thunk_reloc_ptr(base, total, (void **)&s->info.pShaderInfo, sizeof(VkIndirectExecutionSetShaderInfoEXT))) return false; if (!thunk_reloc_VkIndirectExecutionSetShaderInfoEXT(base, total, (VkIndirectExecutionSetShaderInfoEXT *)s->info.pShaderInfo)) return false; }")
                    lines.append("   } else { memset(&s->info, 0, sizeof(s->info)); }")
                elif real_struct(mt) in reachable_structs and struct_has_ptrs(mt) and mt not in unions:
                    rt = real_struct(mt)
                    lines.append(f"   if (!thunk_reloc_{rt}(base, total, ({rt} *)&s->{mn})) return false;")
                continue
            if m["ptr_depth"] == 1:
                if mt == "char":
                    lines.append(f"   if (!thunk_reloc_cstr(base, total, &s->{mn})) return false;")
                elif mt == "void":
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    if cnt != "0" and cnt != "THUNK_STRLEN":
                        lines.append(f"   if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, (size_t)({cnt}))) return false;")
                    else:
                        lines.append(f"   s->{mn} = NULL;")
                elif real_struct(mt) in reachable_structs:
                    rt = real_struct(mt)
                    cnt = c_len_expr(m, "s->", mnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"):
                        cnt = "1"
                    if cnt == "1":
                        lines.append(f"   if (s->{mn}) {{ if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, sizeof({rt}))) return false; if (!thunk_reloc_{rt}(base, total, ({rt} *)s->{mn})) return false; }}")
                    else:
                        lines.append(f"   if (s->{mn}) {{ size_t _n = (size_t)({cnt}); if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, _n * sizeof({rt}))) return false; for (size_t _i = 0; _i < _n; _i++) {{ if (!thunk_reloc_{rt}(base, total, ({rt} *)&s->{mn}[_i])) return false; }} }}")
                elif mt in unions and mt not in POD_UNIONS:
                    lines.append(f"   s->{mn} = NULL;")
                else:
                    if sn == "VkDescriptorSetLayoutBinding" and mn == "pImmutableSamplers":
                        cnt = "s->descriptorCount"
                    elif sn == "VkPipelineViewportStateCreateInfo" and mn in ("pViewports", "pScissors"):
                        cnt = "s->viewportCount" if mn == "pViewports" else "s->scissorCount"
                    elif sn == "VkShaderModuleCreateInfo" and mn == "pCode":
                        lines.append(f"   if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, s->codeSize)) return false;")
                        continue
                    elif sn == "VkSubpassDescription" and mn in ("pInputAttachments", "pColorAttachments", "pResolveAttachments", "pPreserveAttachments"):
                        cnt = "s->inputAttachmentCount" if mn == "pInputAttachments" else ("s->preserveAttachmentCount" if mn == "pPreserveAttachments" else "s->colorAttachmentCount")
                    else:
                        cnt = c_len_expr(m, "s->", mnames, "1")
                        if cnt in ("THUNK_STRLEN", "0"):
                            cnt = "1"
                    lines.append(f"   if (s->{mn}) {{ if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, (size_t)({cnt}) * sizeof({mt}))) return false; }}")
            elif m["ptr_depth"] == 2:
                if mt == "char":
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    lines.append(f"   if (s->{mn}) {{ if (!thunk_reloc_cstr_arr(base, total, &s->{mn}, (size_t)({cnt}))) return false; }}")
                elif real_struct(mt) in reachable_structs:
                    rt = real_struct(mt)
                    cnt = c_len_expr(m, "s->", mnames, "0")
                    if cnt in ("THUNK_STRLEN", "0"):
                        lines.append(f"   s->{mn} = NULL;")
                    else:
                        lines.append(f"   if (s->{mn}) {{ size_t _n = (size_t)({cnt}); if (!thunk_reloc_ptr(base, total, (void **)&s->{mn}, _n * sizeof(void *))) return false; for (size_t _i = 0; _i < _n; _i++) {{ void *_ep = (void *)s->{mn}[_i]; if (_ep) {{ if (!thunk_reloc_ptr(base, total, &_ep, sizeof({rt}))) return false; (({rt} **)s->{mn})[_i] = ({rt} *)_ep; if (!thunk_reloc_{rt}(base, total, ({rt} *)_ep)) return false; }} }} }}")
                else:
                    lines.append(f"   s->{mn} = NULL;")
        lines.append("   return true;")
        lines.append("}")
        return lines

    for sn in sorted_structs:
        st_lines.extend(emit_struct_body_pack(sn))
        st_lines.extend(emit_struct_body_reloc(sn))

    # Emit pNext dispatchers (pack & reloc) for all reachable structs with sType
    st_lines.append("static inline size_t thunk_pack_pnext(struct thunk_buf *b, const void *pnext, struct thunk_out_list *ol) {")
    st_lines.append("   if (!pnext) return 0;")
    st_lines.append("   const VkBaseInStructure *in = (const VkBaseInStructure *)pnext;")
    st_lines.append("   switch ((uint32_t)in->sType) {")
    seen_stypes = set()
    for sn in sorted_structs:
        st = structs[sn]["stype"]
        if st and st not in seen_stypes:
            seen_stypes.add(st)
            st_lines.append(f"   case {st}: return thunk_pack_{sn}(b, (const {sn} *)pnext, ol);")
    st_lines.append("   default: return thunk_pack_pnext(b, in->pNext, ol);")
    st_lines.append("   }")
    st_lines.append("}")

    st_lines.append("static inline bool thunk_reloc_pnext(uint8_t *base, size_t total, void **ppnext) {")
    st_lines.append("   if (!ppnext || !(*ppnext)) return true;")
    st_lines.append("   if (!thunk_reloc_ptr(base, total, ppnext, sizeof(VkBaseInStructure))) return false;")
    st_lines.append("   if (!(*ppnext)) return true;")
    st_lines.append("   VkBaseInStructure *in = (VkBaseInStructure *)(*ppnext);")
    st_lines.append("   size_t off = (uintptr_t)in - (uintptr_t)base;")
    st_lines.append("   switch ((uint32_t)in->sType) {")
    seen_stypes = set()
    for sn in sorted_structs:
        st = structs[sn]["stype"]
        if st and st not in seen_stypes:
            seen_stypes.add(st)
            st_lines.append(f"   case {st}: if (sizeof({sn}) > total - off) return false; return thunk_reloc_{sn}(base, total, ({sn} *)in);")
    st_lines.append("   default: in->pNext = NULL; return true;")
    st_lines.append("   }")
    st_lines.append("}")

    st_lines.append("#endif /* GEN_VK_THUNK_STRUCTS_H */")
    (out_dir / "gen_vk_thunk_structs.h").write_text("\n".join(st_lines) + "\n")

    # ---- Emit gen_vk_thunk_client.inc & gen_vk_thunk_server.inc ----
    cl_lines = ["/* Generated by gen_vk_thunk.py — do not edit manually. */"]
    sv_procs = ["struct vkd_gen_procs {"]
    sv_load = ["static inline void vkd_gen_load_dev_procs(struct vkd_gen_procs *p, PFN_vkGetDeviceProcAddr gdpa, VkDevice dev) {"]
    sv_load_inst = ["static inline void vkd_gen_load_inst_procs(struct vkd_gen_procs *p, PFN_vkGetInstanceProcAddr gipa, VkInstance inst) {"]
    sv_cases = [
        "static inline int vkd_gen_dispatch(struct vkd_client *c, struct vkd_gen_procs *p, uint32_t opcode,",
        "                                   uint8_t *req, uint32_t req_len,",
        "                                   struct thunk_buf *resp, int64_t *out_ret_val) {",
        "   if (out_ret_val) *out_ret_val = 0;",
        "   switch (opcode) {",
    ]
    lookup_entries = []

    for cname in gen_cmds:
        real = cmd_aliases.get(cname, cname)
        c = xml_cmds[real]
        params = c["params"]
        ret = c["ret"]
        route = cmd_route(cname)
        first_ty = params[0]["type"]
        pnames = {p["name"] for p in params}
        is_dev_cmd = first_ty in ("VkDevice", "VkQueue", "VkCommandBuffer")

        sv_procs.append(f"   PFN_{cname} {cname};")
        if is_dev_cmd:
            sv_load.append(f"   p->{cname} = (PFN_{cname})gdpa(dev, \"{cname}\");")
        else:
            sv_load_inst.append(f"   p->{cname} = (PFN_{cname})gipa(inst, \"{cname}\");")

        # Build client signature
        sig_params = []
        for p in params:
            sig_params.append(p["raw"])
        cl_lines.append(f"static VKAPI_ATTR {ret} VKAPI_CALL thunk_{cname}({', '.join(sig_params)}) {{")

        # Check if command has any two-call count+array pattern
        # Usually the last two params: uint32_t* pCount, T* pData
        two_call = None
        if len(params) >= 2:
            pa, pb = params[-2], params[-1]
            if pa["type"] in ("uint32_t", "size_t") and pa["ptr_depth"] == 1 and not pa["is_const"] and pb["ptr_depth"] == 1 and not pb["is_const"] and pb["len"]:
                if pb["len"].split(",")[0].strip() == pa["name"]:
                    two_call = (pa, pb)

        # Build client local argument header struct
        # Fast direct-to-tape path for scalar-only CMD_RING commands (80+ hot vkCmd*:
        # DrawIndexed, Draw, Dispatch, BindPipeline, BindIndexBuffer, DrawIndexedIndirectCount,
        # DispatchIndirect, DrawMeshTasks*, Begin/EndQuery, SetPrimitiveTopology, etc.).
        # Skips _stack[4096], thunk_buf, memset, and double-memcpy under Rosetta 2!
        is_scalar_cmd = (
            route == "CMD_RING"
            and first_ty == "VkCommandBuffer"
            and ret == "void"
            and cname not in ("vkCmdExecuteCommands", "vkCmdPreprocessGeneratedCommandsEXT")
            and all(p["ptr_depth"] == 0 and not p["fixed_len"] for p in params[1:])
        )
        if is_scalar_cmd:
            hdr_fields = []
            for p in params:
                hdr_fields.append(f"{p['type']} {p['name']};")
            dname = params[0]["name"]
            cl_lines.append(f"   typedef struct {{ {' '.join(hdr_fields)} }} _a_t;")
            cl_lines.append(f"   struct thunk_cmdbuf *_cb = (struct thunk_cmdbuf *){dname};")
            cl_lines.append(f"   _a_t *_ap = (_a_t *)thunk_tape_alloc_direct(_cb, VK_THUNK_FN_{cname}, (uint32_t)sizeof(_a_t));")
            cl_lines.append(f"   _a_t _fb; _a_t *_p = _ap ? _ap : &_fb;")
            cl_lines.append(f"   _p->{dname} = (VkCommandBuffer)_cb->hdr.remote;")
            for p in params[1:]:
                pn, pt = p["name"], p["type"]
                if pt in DISPATCHABLE_TYPES:
                    cl_lines.append(f"   _p->{pn} = {pn} ? (({pt})((struct thunk_disp_hdr *){pn})->remote) : VK_NULL_HANDLE;")
                else:
                    cl_lines.append(f"   _p->{pn} = {pn};")
            cl_lines.append(f"   if (!_ap) thunk_send_cmd_ring(_cb, VK_THUNK_FN_{cname}, &_fb, (uint32_t)sizeof(_a_t));")
            cl_lines.append("}")
            lookup_entries.append(f"   if (strcmp(name, \"{cname}\") == 0) return (PFN_vkVoidFunction)thunk_{cname};")
            sv_cases.append(f"   case VK_THUNK_FN_{cname}: {{")
            sv_cases.append(f"      if (!p->{cname}) {{ if (out_ret_val) *out_ret_val = VK_ERROR_EXTENSION_NOT_PRESENT; return -ENOTSUP; }}")
            sv_cases.append(f"      struct {{ {' '.join(hdr_fields)} }} _a;")
            sv_cases.append("      if (req_len < sizeof(_a)) return -EINVAL;")
            sv_cases.append("      memcpy(&_a, req, sizeof(_a));")
            sv_cases.append(f"      p->{cname}({', '.join('_a.' + p['name'] for p in params)});")
            sv_cases.append("      return 0;")
            sv_cases.append("   }")
            continue

        cl_lines.append("   uint8_t _stack[4096];")
        cl_lines.append("   struct thunk_buf _b; thunk_buf_init_stack(&_b, _stack, sizeof(_stack));")
        out_list_needed = any(
            (p["ptr_depth"] == 1 and not p["is_const"] and p["name"] != "pAllocator" and real_struct(p["type"]) in reachable_structs)
            for p in params
        )
        if out_list_needed:
            cl_lines.append("   struct thunk_out_node _ol_st[32]; struct thunk_out_list _ol; thunk_out_list_init(&_ol, _ol_st, 32);")
        else:
            cl_lines.append("   struct thunk_out_list *_olp = NULL; (void)_olp;")

        # Define packed header struct inline (both client & server share same layout)
        hdr_fields = []
        for p in params:
            pn, pt = p["name"], p["type"]
            if p["ptr_depth"] == 0 and p["fixed_len"]:
                hdr_fields.append(f"      {pt} {pn}[{p['fixed_len']}];")
            elif p["ptr_depth"] == 0:
                hdr_fields.append(f"      {pt} {pn};")
            elif pn == "pAllocator":
                hdr_fields.append(f"      uint64_t {pn};")
            else:
                hdr_fields.append(f"      uint64_t {pn}; /* offset or scalar */")

        struct_decl = f"   struct {{ { ' '.join(f.strip() for f in hdr_fields) } }} _a;"
        cl_lines.append(struct_decl)
        cl_lines.append("   memset(&_a, 0, sizeof(_a));")
        cl_lines.append("   size_t _aoff = thunk_buf_reserve(&_b, sizeof(_a), 8);")
        cl_lines.append("   (void)_aoff;")

        # Unwrap dispatch target
        dname = params[0]["name"]
        if first_ty == "VkCommandBuffer":
            cl_lines.append(f"   struct thunk_cmdbuf *_cb = (struct thunk_cmdbuf *){dname};")
            cl_lines.append(f"   _a.{dname} = (VkCommandBuffer)_cb->hdr.remote;")
            if cname == "vkCmdExecuteCommands":
                cl_lines.append("   for (uint32_t _si = 0; _si < commandBufferCount; _si++) { struct thunk_cmdbuf *_scb = (struct thunk_cmdbuf *)pCommandBuffers[_si]; if (_scb && _scb->ring_slot != _cb->ring_slot) thunk_drain_cmd_ring(_scb); }")
        elif first_ty == "VkQueue":
            cl_lines.append(f"   struct thunk_queue *_q = (struct thunk_queue *){dname};")
            cl_lines.append(f"   _a.{dname} = (VkQueue)_q->hdr.remote;")
        elif first_ty == "VkDevice":
            cl_lines.append(f"   struct thunk_device *_dev = (struct thunk_device *){dname};")
            cl_lines.append(f"   _a.{dname} = (VkDevice)_dev->hdr.remote;")
        elif first_ty == "VkPhysicalDevice":
            cl_lines.append(f"   struct thunk_physdev *_pd = (struct thunk_physdev *){dname};")
            cl_lines.append(f"   _a.{dname} = (VkPhysicalDevice)_pd->hdr.remote;")
        elif first_ty == "VkInstance":
            cl_lines.append(f"   struct thunk_instance *_in = (struct thunk_instance *){dname};")
            cl_lines.append(f"   _a.{dname} = (VkInstance)_in->hdr.remote;")

        # Pack remaining params
        ol_arg = "&_ol" if out_list_needed else "NULL"
        for i, p in enumerate(params[1:], start=1):
            pn, pt = p["name"], p["type"]
            if pn == "pAllocator":
                cl_lines.append(f"   _a.{pn} = 0;")
                continue
            if p["ptr_depth"] == 0:
                if p["fixed_len"]:
                    cl_lines.append(f"   if ({pn}) memcpy(_a.{pn}, {pn}, sizeof(_a.{pn}));")
                elif pt in DISPATCHABLE_TYPES:
                    cl_lines.append(f"   _a.{pn} = {pn} ? (({pt})((struct thunk_disp_hdr *){pn})->remote) : VK_NULL_HANDLE;")
                else:
                    cl_lines.append(f"   _a.{pn} = {pn};")
            elif p["ptr_depth"] == 1:
                if two_call and pn == two_call[0]["name"]:
                    cnt_ty = two_call[0]["type"]
                    cl_lines.append(f"   {cnt_ty} _tc_cnt = {pn} ? *{pn} : 0;")
                    cl_lines.append(f"   _a.{pn} = {pn} ? thunk_pack_bytes(&_b, &_tc_cnt, sizeof({cnt_ty})) : 0;")
                elif two_call and pn == two_call[1]["name"]:
                    rt = real_struct(pt)
                    if rt in reachable_structs:
                        cl_lines.append(f"   if ({pn} && _tc_cnt > 0) {{")
                        cl_lines.append(f"      size_t _ao = thunk_buf_reserve(&_b, (size_t)_tc_cnt * sizeof({rt}), _Alignof({rt}));")
                        if struct_has_ptrs(rt):
                            cl_lines.append(f"      if (_ao) for (size_t _i = 0; _i < (size_t)_tc_cnt; _i++) thunk_pack_inline_{rt}(&_b, (_ao - 1) + _i * sizeof({rt}), (const {rt} *)&{pn}[_i], {ol_arg});")
                        else:
                            cl_lines.append(f"      if (_ao) memcpy(_b.data + (_ao - 1), {pn}, (size_t)_tc_cnt * sizeof({rt}));")
                        cl_lines.append(f"      _a.{pn} = _ao;")
                        cl_lines.append(f"   }}")
                    elif pt == "void":
                        cl_lines.append(f"   if ({pn} && _tc_cnt > 0) _a.{pn} = thunk_buf_reserve(&_b, (size_t)_tc_cnt, 8);")
                    else:
                        cl_lines.append(f"   if ({pn} && _tc_cnt > 0) _a.{pn} = thunk_buf_reserve(&_b, (size_t)_tc_cnt * sizeof({pt}), 8);")
                elif pt == "char":
                    cl_lines.append(f"   _a.{pn} = {pn} ? thunk_pack_cstr(&_b, {pn}) : 0;")
                elif pt == "void":
                    cnt = c_len_expr(p, "", pnames, "0")
                    if cnt in ("0", "THUNK_STRLEN"):
                        if "descriptorUpdateTemplate" in pnames and pn == "pData":
                            cnt = "thunk_lookup_dut_size(descriptorUpdateTemplate)"
                        elif "dataSize" in pnames:
                            cnt = "dataSize"
                        elif "size" in pnames:
                            cnt = "size"
                    if p["is_const"]:
                        cl_lines.append(f"   _a.{pn} = ({pn} && ({cnt}) > 0) ? thunk_pack_bytes(&_b, {pn}, (size_t)({cnt})) : 0;")
                    else:
                        cl_lines.append(f"   _a.{pn} = ({pn} && ({cnt}) > 0) ? thunk_buf_reserve(&_b, (size_t)({cnt}), 8) : 0;")
                elif real_struct(pt) in reachable_structs:
                    rt = real_struct(pt)
                    cnt = c_len_expr(p, "", pnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"):
                        cnt = "1"
                    if cnt == "1":
                        cl_lines.append(f"   _a.{pn} = {pn} ? thunk_pack_{rt}(&_b, (const {rt} *){pn}, {ol_arg if not p['is_const'] else 'NULL'}) : 0;")
                    else:
                        cl_lines.append(f"   if ({pn} && ({cnt}) > 0) {{")
                        cl_lines.append(f"      size_t _n = (size_t)({cnt});")
                        cl_lines.append(f"      size_t _ao = thunk_buf_reserve(&_b, _n * sizeof({rt}), _Alignof({rt}));")
                        cl_lines.append(f"      if (_ao) {{")
                        if struct_has_ptrs(rt):
                            cl_lines.append(f"         for (size_t _i = 0; _i < _n; _i++) thunk_pack_inline_{rt}(&_b, (_ao - 1) + _i * sizeof({rt}), (const {rt} *)&{pn}[_i], {ol_arg if not p['is_const'] else 'NULL'});")
                        else:
                            cl_lines.append(f"         memcpy(_b.data + (_ao - 1), {pn}, _n * sizeof({rt}));")
                        cl_lines.append(f"      }}")
                        cl_lines.append(f"      _a.{pn} = _ao;")
                        cl_lines.append(f"   }}")
                elif pt in DISPATCHABLE_TYPES:
                    cnt = c_len_expr(p, "", pnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"): cnt = "1"
                    cl_lines.append(f"   if ({pn} && ({cnt}) > 0) {{")
                    cl_lines.append(f"      size_t _n = (size_t)({cnt});")
                    cl_lines.append(f"      size_t _ao = thunk_buf_reserve(&_b, _n * sizeof(uint64_t), 8);")
                    cl_lines.append(f"      if (_ao) for (size_t _i = 0; _i < _n; _i++) {{ uint64_t _hv = {pn}[_i] ? ((struct thunk_disp_hdr *){pn}[_i])->remote : 0; memcpy(_b.data + (_ao - 1) + _i * 8, &_hv, 8); }}")
                    cl_lines.append(f"      _a.{pn} = _ao;")
                    cl_lines.append(f"   }}")
                else:
                    cnt = c_len_expr(p, "", pnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"): cnt = "1"
                    if p["is_const"]:
                        cl_lines.append(f"   _a.{pn} = ({pn} && ({cnt}) > 0) ? thunk_pack_bytes(&_b, {pn}, (size_t)({cnt}) * sizeof({pt})) : 0;")
                    else:
                        cl_lines.append(f"   if ({pn} && ({cnt}) > 0) _a.{pn} = thunk_pack_bytes(&_b, {pn}, (size_t)({cnt}) * sizeof({pt}));")
            elif p["ptr_depth"] == 2:
                rt = real_struct(pt)
                cnt = c_len_expr(p, "", pnames, "0")
                if cname in ("vkCmdBuildAccelerationStructuresKHR", "vkBuildAccelerationStructuresKHR") and pn == "ppBuildRangeInfos":
                    cl_lines.append("   if (ppBuildRangeInfos && pInfos && infoCount > 0) {")
                    cl_lines.append("      size_t _n = (size_t)infoCount;")
                    cl_lines.append("      size_t _pa = thunk_buf_reserve(&_b, _n * 8, 8);")
                    cl_lines.append("      if (_pa) for (size_t _i = 0; _i < _n; _i++) {")
                    cl_lines.append("         size_t _m = (size_t)pInfos[_i].geometryCount;")
                    cl_lines.append("         uint64_t _ev = (ppBuildRangeInfos[_i] && _m > 0) ? thunk_pack_bytes(&_b, ppBuildRangeInfos[_i], _m * sizeof(VkAccelerationStructureBuildRangeInfoKHR)) : 0;")
                    cl_lines.append("         memcpy(_b.data + (_pa - 1) + _i * 8, &_ev, 8);")
                    cl_lines.append("      }")
                    cl_lines.append("      _a.ppBuildRangeInfos = _pa;")
                    cl_lines.append("   }")
                elif cname == "vkCmdBuildAccelerationStructuresIndirectKHR" and pn == "ppMaxPrimitiveCounts":
                    cl_lines.append("   if (ppMaxPrimitiveCounts && pInfos && infoCount > 0) {")
                    cl_lines.append("      size_t _n = (size_t)infoCount;")
                    cl_lines.append("      size_t _pa = thunk_buf_reserve(&_b, _n * 8, 8);")
                    cl_lines.append("      if (_pa) for (size_t _i = 0; _i < _n; _i++) {")
                    cl_lines.append("         size_t _m = (size_t)pInfos[_i].geometryCount;")
                    cl_lines.append("         uint64_t _ev = (ppMaxPrimitiveCounts[_i] && _m > 0) ? thunk_pack_bytes(&_b, ppMaxPrimitiveCounts[_i], _m * sizeof(uint32_t)) : 0;")
                    cl_lines.append("         memcpy(_b.data + (_pa - 1) + _i * 8, &_ev, 8);")
                    cl_lines.append("      }")
                    cl_lines.append("      _a.ppMaxPrimitiveCounts = _pa;")
                    cl_lines.append("   }")
                elif rt in reachable_structs and cnt not in ("THUNK_STRLEN", "0"):
                    cl_lines.append(f"   if ({pn} && ({cnt}) > 0) {{")
                    cl_lines.append(f"      size_t _n = (size_t)({cnt});")
                    cl_lines.append(f"      size_t _pa = thunk_buf_reserve(&_b, _n * 8, 8);")
                    cl_lines.append(f"      if (_pa) for (size_t _i = 0; _i < _n; _i++) {{ uint64_t _ev = {pn}[_i] ? thunk_pack_{rt}(&_b, (const {rt} *){pn}[_i], NULL) : 0; memcpy(_b.data + (_pa - 1) + _i * 8, &_ev, 8); }}")
                    cl_lines.append(f"      _a.{pn} = _pa;")
                    cl_lines.append(f"   }}")
                else:
                    cl_lines.append(f"   _a.{pn} = 0;")

        cl_lines.append("   if (_b.len >= sizeof(_a)) memcpy(_b.data, &_a, sizeof(_a));")

        # Client dispatch
        if route == "CMD_RING":
            if cname == "vkCmdPreprocessGeneratedCommandsEXT":
                cl_lines.append("   if (stateCommandBuffer) {")
                cl_lines.append("      struct thunk_cmdbuf *_scb = (struct thunk_cmdbuf *)stateCommandBuffer;")
                cl_lines.append("      thunk_flush_cmd_tape(_cb);")
                cl_lines.append("      if (_scb->ring_slot != _cb->ring_slot) thunk_drain_cmd_ring(_scb);")
                cl_lines.append("      else thunk_flush_cmd_tape(_scb);")
                cl_lines.append("   }")
            cl_lines.append(f"   thunk_send_cmd_ring(_cb, VK_THUNK_FN_{cname}, _b.data, (uint32_t)_b.len);")
            if cname == "vkCmdPreprocessGeneratedCommandsEXT":
                cl_lines.append("   if (stateCommandBuffer) {")
                cl_lines.append("      struct thunk_cmdbuf *_scb = (struct thunk_cmdbuf *)stateCommandBuffer;")
                cl_lines.append("      if (_scb->ring_slot != _cb->ring_slot) thunk_drain_cmd_ring(_cb);")
                cl_lines.append("      else thunk_flush_cmd_tape(_cb);")
                cl_lines.append("   }")
            cl_lines.append("   thunk_buf_fini(&_b);")
            if ret == "VkResult":
                cl_lines.append("   return VK_SUCCESS;")
            cl_lines.append("}")
        elif route == "CTRL_RING":
            if cname == "vkDestroyBuffer":
                cl_lines.append("   if (buffer) thunk_cache_buffer_destroy(_dev, buffer);")
            elif cname == "vkDestroyImage":
                cl_lines.append("   if (image) thunk_cache_image_destroy(_dev, image);")
            cl_lines.append(f"   thunk_send_ctrl_ring(_dev, VK_THUNK_FN_{cname}, _b.data, (uint32_t)_b.len);")
            cl_lines.append("   thunk_buf_fini(&_b);")
            cl_lines.append("}")
        else:
            cl_lines.append("   uint8_t *_rptr = NULL; uint32_t _rlen = 0; int64_t _vres = 0;")
            if first_ty == "VkCommandBuffer":
                cl_lines.append("   thunk_drain_cmd_ring(_cb);")
                cl_lines.append("   struct thunk_conn *_conn = _cb->dev->conn;")
            elif first_ty == "VkQueue":
                if cname == "vkQueueBindSparse":
                    cl_lines.append("   thunk_drain_submit_ring(_q->dev);")
                    cl_lines.append("   thunk_drain_ctrl_ring(_q->dev);")
                cl_lines.append("   struct thunk_conn *_conn = _q->dev->conn;")
            elif first_ty == "VkDevice":
                if cname == "vkGetQueryPoolResults":
                    cl_lines.append("   thunk_drain_submit_ring(_dev);")
                    cl_lines.append("   thunk_drain_all_cmd_rings(_dev);")
                if cname not in NO_CTRL_DRAIN_CMDS:
                    cl_lines.append("   thunk_drain_ctrl_ring(_dev);")
                cl_lines.append("   struct thunk_conn *_conn = _dev->conn;")
            elif first_ty == "VkPhysicalDevice":
                cl_lines.append("   struct thunk_conn *_conn = _pd->inst->conn;")
            else:
                cl_lines.append("   struct thunk_conn *_conn = _in->conn;")
            cl_lines.append(f"   int _rc = thunk_rpc_vk_call(_conn, VK_THUNK_FN_{cname}, _b.data, (uint32_t)_b.len, &_rptr, &_rlen, &_vres);")
            cl_lines.append("   if (_rc == 0 && _rptr && _rlen >= sizeof(_a)) {")
            if two_call:
                cpn = two_call[0]["name"]
                cnt_ty = two_call[0]["type"]
                cl_lines.append(f"      {cnt_ty} _srv_cnt = _tc_cnt;")
                cl_lines.append(f"      if (_a.{cpn} > 0 && _a.{cpn} - 1 + sizeof({cnt_ty}) <= _rlen) memcpy(&_srv_cnt, _rptr + (_a.{cpn} - 1), sizeof({cnt_ty}));")
                cl_lines.append(f"      {cnt_ty} _copy_cnt = ({two_call[1]['name']} && _srv_cnt < _tc_cnt) ? _srv_cnt : _tc_cnt; (void)_copy_cnt;")
            # Unpack outputs
            if out_list_needed:
                cl_lines.append("      thunk_unpack_pnext_list(_rptr, _rlen, &_ol);")
            for p in params[1:]:
                pn, pt = p["name"], p["type"]
                if p["ptr_depth"] == 1 and not p["is_const"] and pn != "pAllocator":
                    if pt == "void":
                        if two_call and pn == two_call[1]["name"]:
                            cl_lines.append(f"      if ({pn} && _a.{pn} > 0 && _copy_cnt > 0 && _a.{pn} - 1 + (size_t)_copy_cnt <= _rlen) memcpy({pn}, _rptr + (_a.{pn} - 1), (size_t)_copy_cnt);")
                        else:
                            cnt = c_len_expr(p, "", pnames, "0")
                            if cnt in ("0", "THUNK_STRLEN"):
                                if "dataSize" in pnames: cnt = "dataSize"
                                elif "size" in pnames: cnt = "size"
                            cl_lines.append(f"      if ({pn} && _a.{pn} > 0 && ({cnt}) > 0 && _a.{pn} - 1 + (size_t)({cnt}) <= _rlen) memcpy({pn}, _rptr + (_a.{pn} - 1), (size_t)({cnt}));")
                    elif two_call and pn == two_call[1]["name"] and real_struct(pt) not in reachable_structs:
                        cl_lines.append(f"      if ({pn} && _a.{pn} > 0 && _copy_cnt > 0 && _a.{pn} - 1 + (size_t)_copy_cnt * sizeof({pt}) <= _rlen) memcpy({pn}, _rptr + (_a.{pn} - 1), (size_t)_copy_cnt * sizeof({pt}));")
                    elif two_call and pn == two_call[1]["name"] and real_struct(pt) in reachable_structs and not struct_has_ptrs(real_struct(pt)):
                        cl_lines.append(f"      if ({pn} && _a.{pn} > 0 && _copy_cnt > 0 && _a.{pn} - 1 + (size_t)_copy_cnt * sizeof({pt}) <= _rlen) memcpy({pn}, _rptr + (_a.{pn} - 1), (size_t)_copy_cnt * sizeof({pt}));")
                    elif real_struct(pt) not in reachable_structs:
                        cnt = c_len_expr(p, "", pnames, "1")
                        if cnt in ("THUNK_STRLEN", "0"): cnt = "1"
                        cl_lines.append(f"      if ({pn} && _a.{pn} > 0 && ({cnt}) > 0 && _a.{pn} - 1 + (size_t)({cnt}) * sizeof({pt}) <= _rlen) memcpy({pn}, _rptr + (_a.{pn} - 1), (size_t)({cnt}) * sizeof({pt}));")
            cl_lines.append("   }")
            # Post-hooks to keep client caches coherent on create/destroy/bind
            if cname == "vkCreateBuffer":
                cl_lines.append("   if (_rc == 0 && _vres == VK_SUCCESS && pBuffer && *pBuffer) thunk_cache_buffer_create(_dev, *pBuffer, pCreateInfo);")
            elif cname == "vkDestroyBuffer":
                cl_lines.append("   if (buffer) thunk_cache_buffer_destroy(_dev, buffer);")
            elif cname == "vkDestroyImage":
                cl_lines.append("   if (image) thunk_cache_image_destroy(_dev, image);")
            elif cname == "vkCreateAccelerationStructureKHR":
                cl_lines.append("   if (_rc == 0 && _vres == VK_SUCCESS && pAccelerationStructure && *pAccelerationStructure) thunk_cache_as_create(_dev, *pAccelerationStructure);")
            elif cname == "vkDestroyAccelerationStructureKHR":
                cl_lines.append("   if (accelerationStructure) thunk_cache_as_destroy(_dev, accelerationStructure);")
            elif cname in ("vkCreateDescriptorUpdateTemplate", "vkCreateDescriptorUpdateTemplateKHR"):
                cl_lines.append("   if (_rc == 0 && _vres == VK_SUCCESS && pDescriptorUpdateTemplate && *pDescriptorUpdateTemplate) thunk_cache_dut_create(*pDescriptorUpdateTemplate, pCreateInfo);")
            elif cname in ("vkDestroyDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplateKHR"):
                cl_lines.append("   if (descriptorUpdateTemplate) thunk_cache_dut_destroy(descriptorUpdateTemplate);")
            elif cname in ("vkGetPhysicalDeviceFeatures2", "vkGetPhysicalDeviceFeatures2KHR"):
                cl_lines.append("   if (_rc == 0 && pFeatures) thunk_sanitize_features2(pFeatures);")
            cl_lines.append("   free(_rptr);")
            if out_list_needed:
                cl_lines.append("   thunk_out_list_fini(&_ol);")
            cl_lines.append("   thunk_buf_fini(&_b);")
            if ret == "void":
                cl_lines.append("}")
            elif ret == "VkResult":
                cl_lines.append("   return (_rc == 0) ? (VkResult)_vres : VK_ERROR_DEVICE_LOST;")
                cl_lines.append("}")
            elif ret == "VkBool32":
                cl_lines.append("   return (_rc == 0) ? (VkBool32)_vres : VK_FALSE;")
                cl_lines.append("}")
            else:
                cl_lines.append(f"   return ({ret})_vres;")
                cl_lines.append("}")

        lookup_entries.append(f"   if (strcmp(name, \"{cname}\") == 0) return (PFN_vkVoidFunction)thunk_{cname};")

        # Server case
        sv_cases.append(f"   case VK_THUNK_FN_{cname}: {{")
        sv_cases.append(f"      if (!p->{cname}) {{ if (out_ret_val) *out_ret_val = VK_ERROR_EXTENSION_NOT_PRESENT; return -ENOTSUP; }}")
        sv_cases.append(f"      {struct_decl[3:]}")
        sv_cases.append("      if (req_len < sizeof(_a)) return -EINVAL;")
        sv_cases.append("      memcpy(&_a, req, sizeof(_a));")
        # Relocate all pointer params in-place inside req!
        call_args = []
        for i, p in enumerate(params):
            pn, pt = p["name"], p["type"]
            if p["ptr_depth"] == 0:
                call_args.append(f"_a.{pn}")
            elif pn == "pAllocator":
                call_args.append("NULL")
            elif p["ptr_depth"] == 1:
                if two_call and pn == two_call[0]["name"]:
                    cnt_ty = two_call[0]["type"]
                    sv_cases.append(f"      {cnt_ty} *_p_{pn} = NULL; if (_a.{pn}) {{ void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, sizeof({cnt_ty}))) return -EINVAL; _p_{pn} = ({cnt_ty} *)_vp; }}")
                    call_args.append(f"_p_{pn}")
                elif two_call and pn == two_call[1]["name"]:
                    rt = real_struct(pt)
                    sz_expr = f"sizeof({rt})" if rt in reachable_structs else (f"1" if pt == "void" else f"sizeof({pt})")
                    sv_cases.append(f"      {pt} *_p_{pn} = NULL; if (_a.{pn} && _p_{two_call[0]['name']}) {{ size_t _n = (size_t)(*_p_{two_call[0]['name']}); void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, _n * {sz_expr})) return -EINVAL; _p_{pn} = ({pt} *)_vp; ")
                    if rt in reachable_structs and struct_has_ptrs(rt):
                        sv_cases.append(f"         for (size_t _i = 0; _i < _n; _i++) if (!thunk_reloc_{rt}(req, req_len, ({rt} *)&_p_{pn}[_i])) return -EINVAL;")
                    sv_cases.append("      }")
                    call_args.append(f"_p_{pn}")
                elif pt == "char":
                    sv_cases.append(f"      const char *_p_{pn} = (const char *)_a.{pn}; if (!thunk_reloc_cstr(req, req_len, &_p_{pn})) return -EINVAL;")
                    call_args.append(f"_p_{pn}")
                elif pt == "void":
                    cnt = c_len_expr(p, "_a.", pnames, "0")
                    if cnt in ("0", "THUNK_STRLEN"):
                        if "descriptorUpdateTemplate" in pnames and pn == "pData": cnt = "0"
                        elif "dataSize" in pnames: cnt = "_a.dataSize"
                        elif "size" in pnames: cnt = "_a.size"
                    sv_cases.append(f"      void *_p_{pn} = (void *)_a.{pn}; if (_p_{pn}) {{ if (!thunk_reloc_ptr(req, req_len, &_p_{pn}, (size_t)({cnt}))) return -EINVAL; }}")
                    call_args.append(f"_p_{pn}")
                elif real_struct(pt) in reachable_structs:
                    rt = real_struct(pt)
                    cnt = c_len_expr(p, "_a.", pnames, "1")
                    if cnt in ("THUNK_STRLEN", "0"): cnt = "1"
                    if cnt == "1":
                        sv_cases.append(f"      {rt} *_p_{pn} = NULL; if (_a.{pn}) {{ void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, sizeof({rt}))) return -EINVAL; _p_{pn} = ({rt} *)_vp; if (!thunk_reloc_{rt}(req, req_len, _p_{pn})) return -EINVAL; }}")
                    else:
                        sv_cases.append(f"      {rt} *_p_{pn} = NULL; if (_a.{pn}) {{ size_t _n = (size_t)({cnt}); void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, _n * sizeof({rt}))) return -EINVAL; _p_{pn} = ({rt} *)_vp; for (size_t _i = 0; _i < _n; _i++) if (!thunk_reloc_{rt}(req, req_len, &_p_{pn}[_i])) return -EINVAL; }}")
                    call_args.append(f"({ 'const ' if p['is_const'] else '' }{pt} *)_p_{pn}")
                else:
                    cnt = c_len_expr(p, "_a.", pnames, "1")
                    cnt = cnt.replace("_a.pAllocateInfo->commandBufferCount", "(_p_pAllocateInfo ? _p_pAllocateInfo->commandBufferCount : 0)")
                    cnt = cnt.replace("_a.pAllocateInfo->descriptorSetCount", "(_p_pAllocateInfo ? _p_pAllocateInfo->descriptorSetCount : 0)")
                    cnt = cnt.replace("_a.pBuildInfo->geometryCount", "(_p_pBuildInfo ? _p_pBuildInfo->geometryCount : 0)")
                    if cnt in ("THUNK_STRLEN", "0"): cnt = "1"
                    sv_cases.append(f"      {pt} *_p_{pn} = NULL; if (_a.{pn}) {{ void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, (size_t)({cnt}) * sizeof({pt}))) return -EINVAL; _p_{pn} = ({pt} *)_vp; }}")
                    call_args.append(f"({ 'const ' if p['is_const'] else '' }{pt} *)_p_{pn}")
            elif p["ptr_depth"] == 2:
                rt = real_struct(pt)
                cnt = c_len_expr(p, "_a.", pnames, "0")
                if cname in ("vkCmdBuildAccelerationStructuresKHR", "vkBuildAccelerationStructuresKHR") and pn == "ppBuildRangeInfos":
                    sv_cases.append("      const VkAccelerationStructureBuildRangeInfoKHR **_p_ppBuildRangeInfos = NULL;")
                    sv_cases.append("      if (_a.ppBuildRangeInfos && _p_pInfos && _a.infoCount > 0) {")
                    sv_cases.append("         size_t _n = (size_t)_a.infoCount; void *_vp = (void *)_a.ppBuildRangeInfos;")
                    sv_cases.append("         if (!thunk_reloc_ptr(req, req_len, &_vp, _n * 8)) return -EINVAL;")
                    sv_cases.append("         _p_ppBuildRangeInfos = (const VkAccelerationStructureBuildRangeInfoKHR **)_vp;")
                    sv_cases.append("         for (size_t _i = 0; _i < _n; _i++) {")
                    sv_cases.append("            void *_ep = (void *)_p_ppBuildRangeInfos[_i]; size_t _m = (size_t)_p_pInfos[_i].geometryCount;")
                    sv_cases.append("            if (_ep) { if (!thunk_reloc_ptr(req, req_len, &_ep, _m * sizeof(VkAccelerationStructureBuildRangeInfoKHR))) return -EINVAL; _p_ppBuildRangeInfos[_i] = (const VkAccelerationStructureBuildRangeInfoKHR *)_ep; }")
                    sv_cases.append("         }")
                    sv_cases.append("      }")
                    call_args.append("_p_ppBuildRangeInfos")
                elif cname == "vkCmdBuildAccelerationStructuresIndirectKHR" and pn == "ppMaxPrimitiveCounts":
                    sv_cases.append("      const uint32_t **_p_ppMaxPrimitiveCounts = NULL;")
                    sv_cases.append("      if (_a.ppMaxPrimitiveCounts && _p_pInfos && _a.infoCount > 0) {")
                    sv_cases.append("         size_t _n = (size_t)_a.infoCount; void *_vp = (void *)_a.ppMaxPrimitiveCounts;")
                    sv_cases.append("         if (!thunk_reloc_ptr(req, req_len, &_vp, _n * 8)) return -EINVAL;")
                    sv_cases.append("         _p_ppMaxPrimitiveCounts = (const uint32_t **)_vp;")
                    sv_cases.append("         for (size_t _i = 0; _i < _n; _i++) {")
                    sv_cases.append("            void *_ep = (void *)_p_ppMaxPrimitiveCounts[_i]; size_t _m = (size_t)_p_pInfos[_i].geometryCount;")
                    sv_cases.append("            if (_ep) { if (!thunk_reloc_ptr(req, req_len, &_ep, _m * sizeof(uint32_t))) return -EINVAL; _p_ppMaxPrimitiveCounts[_i] = (const uint32_t *)_ep; }")
                    sv_cases.append("         }")
                    sv_cases.append("      }")
                    call_args.append("_p_ppMaxPrimitiveCounts")
                elif rt in reachable_structs and cnt not in ("THUNK_STRLEN", "0"):
                    sv_cases.append(f"      const {rt} **_p_{pn} = NULL; if (_a.{pn}) {{ size_t _n = (size_t)({cnt}); void *_vp = (void *)_a.{pn}; if (!thunk_reloc_ptr(req, req_len, &_vp, _n * 8)) return -EINVAL; _p_{pn} = (const {rt} **)_vp; for (size_t _i = 0; _i < _n; _i++) {{ void *_ep = (void *)_p_{pn}[_i]; if (_ep) {{ if (!thunk_reloc_ptr(req, req_len, &_ep, sizeof({rt}))) return -EINVAL; _p_{pn}[_i] = (const {rt} *)_ep; if (!thunk_reloc_{rt}(req, req_len, ({rt} *)_ep)) return -EINVAL; }} }} }}")
                    call_args.append(f"(const {pt} *const *)_p_{pn}")
                else:
                    call_args.append("NULL")

        # Execute backend call
        call_expr = f"p->{cname}({', '.join(call_args)})"
        if ret == "void":
            sv_cases.append(f"      {call_expr};")
        else:
            sv_cases.append(f"      int64_t _vr = (int64_t){call_expr};")
            sv_cases.append("      if (out_ret_val) *out_ret_val = _vr;")

        if route == "SYNC_RPC":
            # Send mutated req arena directly back (all output structs & arrays populated in-place!)
            sv_cases.append("      if (resp && req_len > 0) thunk_pack_bytes(resp, req, req_len);")
        sv_cases.append("      return 0;")
        sv_cases.append("   }")

    # Also include handwritten device/instance procs in vkd_gen_procs so nvk_vkd.c can call them directly
    extra_dev = [
        "vkDestroyDevice", "vkCreateCommandPool", "vkDestroyCommandPool", "vkResetCommandPool",
        "vkAllocateCommandBuffers", "vkFreeCommandBuffers", "vkEndCommandBuffer", "vkResetCommandBuffer",
        "vkAllocateMemory", "vkFreeMemory", "vkQueueSubmit", "vkQueueSubmit2", "vkQueueWaitIdle",
        "vkDeviceWaitIdle", "vkBindBufferMemory", "vkGetBufferDeviceAddress",
        "vkGetAccelerationStructureDeviceAddressKHR", "vkCreateImageView", "vkDestroyImageView",
        "vkCreateSampler", "vkDestroySampler", "vkGetDescriptorEXT", "vkCreateSemaphore",
        "vkDestroySemaphore", "vkGetSemaphoreCounterValue", "vkWaitSemaphores", "vkWaitForFences",
    ]
    extra_inst = ["vkGetPhysicalDeviceMemoryProperties"]
    for en in extra_dev:
        if f"   PFN_{en} {en};" not in sv_procs:
            sv_procs.append(f"   PFN_{en} {en};")
            sv_load.append(f"   p->{en} = (PFN_{en})gdpa(dev, \"{en}\");")
    for en in extra_inst:
        if f"   PFN_{en} {en};" not in sv_procs:
            sv_procs.append(f"   PFN_{en} {en};")
            sv_load_inst.append(f"   p->{en} = (PFN_{en})gipa(inst, \"{en}\");")

    sv_procs.append("};")
    sv_load.append("}")
    sv_load_inst.append("}")
    sv_cases.append("   default: return -ENOSYS;")
    sv_cases.append("   }")
    sv_cases.append("}")

    cl_lines.append("static PFN_vkVoidFunction thunk_gen_lookup_proc(const char *name) {")
    cl_lines.append("   if (!name) return NULL;")
    cl_lines.extend(lookup_entries)
    cl_lines.append("   return NULL;")
    cl_lines.append("}")

    (out_dir / "gen_vk_thunk_client.inc").write_text("\n".join(cl_lines) + "\n")
    (out_dir / "gen_vk_thunk_procs.h").write_text(
        "\n".join(["#ifndef GEN_VK_THUNK_PROCS_H", "#define GEN_VK_THUNK_PROCS_H 1"] + sv_procs + ["#endif"]) + "\n"
    )
    (out_dir / "gen_vk_thunk_server.inc").write_text(
        "\n".join(sv_load_inst + [""] + sv_load + [""] + sv_cases) + "\n"
    )
    print(f"[gen_vk_thunk] Generated {len(gen_cmds)} commands, {len(reachable_structs)} structs (skipped {len(skipped)} foreign/unused).")


if __name__ == "__main__":
    main()
