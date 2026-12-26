// LD_PRELOAD for `fly` in tests/loopback.py: its game controller is a file whose first character is the right shoulder button (1 held, 0 released, anything else unplugged)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <linux/input.h>
#include <stdarg.h>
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
    static int (*original)(int, unsigned long, ...);
    if(!original){
        original = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
    }
    return original(device, request, data);
}
