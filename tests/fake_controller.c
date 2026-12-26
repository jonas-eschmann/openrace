// LD_PRELOAD for `fly` in tests/loopback.py: its game controller is a file whose first character is the right shoulder button (1 held, 0 released, anything else unplugged).
// With --manual the file holds the 8 axes of the radio, 0 to 2047, separated by spaces
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <linux/input.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int ioctl(int device, unsigned long request, ...){
    va_list arguments;
    va_start(arguments, request);
    void* data = va_arg(arguments, void*);
    va_end(arguments);
    if(_IOC_TYPE(request) == 'E' && _IOC_NR(request) == _IOC_NR(EVIOCGKEY(0))){
        char button = 0;
        if(pread(device, &button, 1, 0) != 1 || (button != '0' && button != '1')){
            errno = ENODEV;
            return -1;
        }
        memset(data, 0, _IOC_SIZE(request));
        if(button == '1'){
            ((unsigned char*)data)[BTN_TR/8] |= 1 << (BTN_TR % 8);
        }
        return 0;
    }
    if(_IOC_TYPE(request) == 'E' && _IOC_NR(request) >= 0x40 && _IOC_NR(request) < 0x48){
        char text[128] = {0};
        int axes[8];
        if(pread(device, text, sizeof(text) - 1, 0) <= 0 || sscanf(text, "%d %d %d %d %d %d %d %d", axes, axes + 1, axes + 2, axes + 3, axes + 4, axes + 5, axes + 6, axes + 7) != 8){
            errno = ENODEV;
            return -1;
        }
        struct input_absinfo* info = data;
        memset(info, 0, sizeof(*info));
        info->maximum = 2047;
        info->value = axes[_IOC_NR(request) - 0x40];
        return 0;
    }
    static int (*original)(int, unsigned long, ...);
    if(!original){
        original = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
    }
    return original(device, request, data);
}
