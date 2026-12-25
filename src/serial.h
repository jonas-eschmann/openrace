#pragma once
#include <asm/termbits.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

// Raw non-blocking terminals: the radio at any baud rate, the keyboard at baud 0 (= unchanged)
inline int open_raw(const std::string& path, int baud){
    const int fd = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    termios2 settings;
    if(fd < 0 || ioctl(fd, TCGETS2, &settings) != 0){
        throw std::runtime_error("cannot open " + path);
    }
    settings.c_lflag &= ~(ICANON | ECHO);
    if(baud > 0){
        settings.c_iflag = settings.c_oflag = settings.c_lflag = 0;
        settings.c_cflag = CS8 | CREAD | CLOCAL | BOTHER;
        settings.c_ispeed = settings.c_ospeed = baud;
    }
    if(ioctl(fd, TCSETS2, &settings) != 0){
        throw std::runtime_error("cannot configure " + path);
    }
    return fd;
}
