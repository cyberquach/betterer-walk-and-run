// Direct3D 12's Independent Devices, as far as this mod calls them: a device
// of the mod's own, which nothing else in the process is handed.
//
// Declared here by hand so that no particular Windows SDK is needed. Method
// order and GUIDs are from Microsoft's DirectX-Headers, include/directx/d3d12.idl:
// https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/d3d12.idl
#pragma once
#ifdef _WIN32
#include <d3d12.h>

namespace iw::independent {

// CLSID_D3D12DeviceFactory, ID3D12DeviceFactory.
inline constexpr GUID kFactoryClass = {0x114863bf, 0xc386, 0x4aee, {0xb3, 0x9d, 0x8f, 0x0b, 0xbb, 0x06, 0x29, 0x55}};
inline constexpr GUID kFactoryInterface = {0x61f307d3, 0xd34e, 0x4e7c, {0x83, 0x74, 0x3b, 0xa4, 0xde, 0x23, 0xcc, 0xcb}};
// IDMLDevice.
inline constexpr GUID kDmlDevice = {0x6dbd6437, 0x96fd, 0x423f, {0xa9, 0x8c, 0xae, 0x5e, 0x7c, 0x2a, 0x57, 0x3f}};
// D3D12_DEVICE_FACTORY_FLAG_DISALLOW_STORING_NEW_DEVICE_AS_SINGLETON, and not
// ALLOW_RETURNING_EXISTING_DEVICE: the device made is new, and is not then
// handed to whoever next asks Direct3D for one.
inline constexpr UINT kStrictFlags = 0x4;

struct Factory : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE InitializeFromGlobalState() = 0;
    virtual HRESULT STDMETHODCALLTYPE ApplyToGlobalState() = 0;
    virtual HRESULT STDMETHODCALLTYPE SetFlags(UINT flags) = 0;
    virtual UINT STDMETHODCALLTYPE GetFlags() = 0;
    virtual HRESULT STDMETHODCALLTYPE GetConfigurationInterface(REFCLSID clsid, REFIID iid, void** out) = 0;
    virtual HRESULT STDMETHODCALLTYPE EnableExperimentalFeatures(UINT count, const IID* ids, void* configs, UINT* sizes) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL level, REFIID iid, void** out) = 0;
};

// CLSID_D3D12SDKConfiguration, ID3D12SDKConfiguration1: a factory over the
// Direct3D 12 runtime the mod comes with (Microsoft.Direct3D.D3D12 1.619.5,
// in Agility/), for a Windows whose own has none.
inline constexpr UINT kAgilityVersion = 619;
inline constexpr GUID kConfigurationClass = {0x7cda6aca, 0xa03e, 0x49c8, {0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce}};
inline constexpr GUID kConfigurationInterface = {0x8aaf9303, 0xad25, 0x48b9, {0x9a, 0x57, 0xd9, 0xc3, 0x7e, 0x00, 0x9d, 0x9f}};

struct Configuration : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SetSDKVersion(UINT version, LPCSTR path) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateDeviceFactory(UINT version, LPCSTR path, REFIID iid, void** out) = 0;
    virtual void STDMETHODCALLTYPE FreeUnusedSDKs() = 0;
};

// d3d12.dll's D3D12GetInterface and DirectML.dll's DMLCreateDevice.
using GetInterface = HRESULT(WINAPI*)(REFCLSID, REFIID, void**);
using CreateDml = HRESULT(WINAPI*)(ID3D12Device*, UINT, REFIID, void**);

}  // namespace iw::independent
#endif
