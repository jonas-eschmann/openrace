// The adapter's WiFi receiver keeps looking for packets while it is used as a radio, and each false alarm replaces 48 samples (1.2 us) by zeros:
// dashes in the picture. BirriaSDR has no function to stop that, hence the use of its internals. Register and value are from the fork
// github.com/Tangy-Soup/BirriaSDR-windows (MIT, src/chips/mt7921_detect.c). The setting is volatile: unplugging the adapter clears it.
#include "internal.h"

int suppress_packet_detector(birriasdr_dev_t* dev){ // BIRRIASDR_ERROR_BUSY until the capture is running
    const uint32_t address = 0x8300011c, mask = 0x000f0000, suppress = 0x00080000;
    uint32_t value = 0;
    pthread_mutex_lock(&dev->control_mutex);
    int result = BIRRIASDR_ERROR_BUSY;
    if(atomic_load(&dev->run_state) == BS_RUNNING && dev->control_ready){
        result = bs_update32(dev, BS_MMIO, address, mask, suppress);
        if(result == 0){
            result = bs_read32(dev, BS_MMIO, address, &value);
        }
        if(result == 0 && (value & mask) != suppress){
            result = BIRRIASDR_ERROR_STATE;
        }
    }
    pthread_mutex_unlock(&dev->control_mutex);
    return result;
}
