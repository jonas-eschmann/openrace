#include "mac_controls.h"
#import <GameController/GameController.h>
#include <IOKit/hid/IOHIDManager.h>
#include <stdexcept>

static bool matches(NSString* product, const std::string& name){
    return name == "auto" || [product isEqualToString:[NSString stringWithUTF8String:name.c_str()]];
}

struct Deadman::State{
    GCController* controller = nil;
};

Deadman::Deadman(const std::string& name): state(std::make_unique<State>()){
    @autoreleasepool{
        GCController.shouldMonitorBackgroundEvents = YES;
        // Controller discovery and disconnect notifications run on the main loop.
        [GCController controllers];
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.5, false);
        for(GCController* controller in GCController.controllers){
            if(!controller.extendedGamepad.rightShoulder || !matches(controller.vendorName, name)) continue;
            if(state->controller) throw std::runtime_error("multiple controllers, specify --deadman with a unique vendor name");
            state->controller = controller;
        }
        if(!state->controller) throw std::runtime_error("no game controller with a right shoulder button (" + name + ")");
    }
}
Deadman::~Deadman() = default;

bool Deadman::held() const{
    @autoreleasepool{
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, false);
        // Never transfer control to a different or reconnected gamepad.
        if(!state->controller || ![GCController.controllers containsObject:state->controller]){
            state->controller = nil;
            return false;
        }
        return state->controller.extendedGamepad.rightShoulder.isPressed;
    }
}

struct MacRadio::State{
    IOHIDManagerRef manager = IOHIDManagerCreate(kCFAllocatorDefault, kIOHIDOptionsTypeNone);
    IOHIDDeviceRef device = nullptr;
    IOHIDElementRef axes[8] = {};
    bool disconnected = false;
    ~State(){
        if(device){
            IOHIDDeviceUnscheduleFromRunLoop(device, CFRunLoopGetMain(), kCFRunLoopDefaultMode);
            IOHIDDeviceClose(device, kIOHIDOptionsTypeNone);
            CFRelease(device);
        }
        if(manager) CFRelease(manager);
    }
};

MacRadio::MacRadio(const std::string& name): state(std::make_unique<State>()){
    @autoreleasepool{
        if(!state->manager) throw std::runtime_error("cannot create HID manager");
        IOHIDManagerSetDeviceMatching(state->manager, nullptr);
        NSSet* devices = CFBridgingRelease(IOHIDManagerCopyDevices(state->manager));
        for(id candidate in devices){
            auto device = (__bridge IOHIDDeviceRef)candidate;
            if(!IOHIDDeviceConformsTo(device, kHIDPage_GenericDesktop, kHIDUsage_GD_Joystick) && !IOHIDDeviceConformsTo(device, kHIDPage_GenericDesktop, kHIDUsage_GD_GamePad)) continue;
            NSString* product = (__bridge NSString*)IOHIDDeviceGetProperty(device, CFSTR(kIOHIDProductKey));
            if(!([product containsString:@"EdgeTX"] || [product containsString:@"OpenTX"]) || !matches(product, name)) continue;
            if(state->device) throw std::runtime_error("multiple radios, specify --manual with a unique product name");
            if(IOHIDDeviceOpen(device, kIOHIDOptionsTypeNone) != kIOReturnSuccess) throw std::runtime_error("cannot open USB joystick");
            CFRetain(device);
            state->device = device;
            IOHIDDeviceRegisterRemovalCallback(device, [](void* context, IOReturn, void*){
                static_cast<State*>(context)->disconnected = true;
            }, state.get());
            IOHIDDeviceScheduleWithRunLoop(device, CFRunLoopGetMain(), kCFRunLoopDefaultMode);
            NSArray* elements = CFBridgingRelease(IOHIDDeviceCopyMatchingElements(device, nullptr, kIOHIDOptionsTypeNone));
            for(id item in elements){
                auto element = (__bridge IOHIDElementRef)item;
                if(IOHIDElementGetUsagePage(element) != kHIDPage_GenericDesktop || (IOHIDElementGetType(element) != kIOHIDElementTypeInput_Misc && IOHIDElementGetType(element) != kIOHIDElementTypeInput_Axis)) continue;
                // EdgeTX reports X, Y, Z, Rx, Ry, Rz, Slider and Dial in channel order.
                unsigned axis = IOHIDElementGetUsage(element) - kHIDUsage_GD_X;
                if(axis < 8){
                    if(state->axes[axis]) throw std::runtime_error("ambiguous joystick axis");
                    state->axes[axis] = element;
                }
            }
        }
        if(!state->device) throw std::runtime_error("no EdgeTX or OpenTX USB joystick (" + name + ")");
    }
}
MacRadio::~MacRadio() = default;

bool MacRadio::axis(int number, float& value) const{
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, false);
    if(state->disconnected || number < 0 || number >= 8) return false;
    const auto element = state->axes[number];
    IOHIDValueRef sample = nullptr;
    if(!element || IOHIDDeviceGetValue(state->device, element, &sample) != kIOReturnSuccess || !sample) return false;
    const auto low = IOHIDElementGetLogicalMin(element), high = IOHIDElementGetLogicalMax(element), raw = IOHIDValueGetIntegerValue(sample);
    if(high <= low || raw < low || raw > high) return false;
    value = 2.f*(raw - low)/(high - low) - 1;
    return true;
}
