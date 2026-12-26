#pragma once
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Files are written by their own thread: a slow disk once held the control loop for 0.8 s in mid-race
struct Recorder{
    static constexpr size_t MAX_WAITING = 256; // blocks; video beyond that is dropped
    std::vector<std::ofstream> files;
    std::deque<std::pair<int, std::string>> waiting;
    std::mutex mutex;
    std::condition_variable wake;
    bool done = false;
    long dropped = 0;
    std::thread writer;
    Recorder(const std::vector<std::string>& paths){
        for(const auto& path: paths){
            files.emplace_back(path, std::ios::binary);
        }
        writer = std::thread([this]{ run(); });
    }
    ~Recorder(){
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
        }
        wake.notify_one();
        writer.join();
    }
    bool write(int file, std::string block, bool droppable = false){
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(droppable && waiting.size() > MAX_WAITING){
                dropped++;
                return false;
            }
            waiting.emplace_back(file, std::move(block));
        }
        wake.notify_one();
        return true;
    }
    void run(){
        std::unique_lock<std::mutex> lock(mutex);
        while(true){
            if(waiting.empty() && !done){ // visualize_flight.py --live reads along; last file first, so that an update is not visible before its marks and picture
                lock.unlock();
                for(auto file = files.rbegin(); file != files.rend(); ++file){
                    file->flush();
                }
                lock.lock();
            }
            wake.wait(lock, [this]{ return done || !waiting.empty(); });
            if(waiting.empty()){
                return;
            }
            const auto [file, block] = std::move(waiting.front());
            waiting.pop_front();
            lock.unlock();
            files[file].write(block.data(), block.size());
            lock.lock();
        }
    }
};
