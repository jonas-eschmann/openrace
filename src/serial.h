#pragma once
#ifdef __APPLE__
#include <termios.h>
#include <IOKit/serial/ioss.h>
#else
#include <asm/termbits.h>
#endif
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

// Raw non-blocking serial port at any baud rate
inline int open_raw(const std::string& path, int baud){
    const int fd = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
#ifdef __APPLE__
    termios settings{};
    settings.c_cflag = CS8 | CREAD | CLOCAL;
    speed_t speed = baud;
    // Apply raw mode at a standard rate first. IOSSIOSPEED sets the custom rate last.
    if(fd < 0 || cfsetspeed(&settings, B9600) != 0 || tcsetattr(fd, TCSANOW, &settings) != 0 || ioctl(fd, IOSSIOSPEED, &speed) != 0){
        if(fd >= 0) ::close(fd);
        throw std::runtime_error("cannot open or configure " + path);
    }
#else
    termios2 settings;
    if(fd < 0 || ioctl(fd, TCGETS2, &settings) != 0){
        throw std::runtime_error("cannot open " + path);
    }
    settings.c_iflag = settings.c_oflag = settings.c_lflag = 0;
    settings.c_cflag = CS8 | CREAD | CLOCAL | BOTHER;
    settings.c_ispeed = settings.c_ospeed = baud;
    if(ioctl(fd, TCSETS2, &settings) != 0){
        throw std::runtime_error("cannot configure " + path);
    }
#endif
    return fd;
}
