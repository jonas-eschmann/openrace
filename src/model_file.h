#pragma once
#include <rl_tools/persist/backends/tar/operations_cpu.h>
// include after the persist headers of the layers: save and load are found at the point of definition
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace rl_tools{
    template <typename DEVICE, typename MODEL>
    void save_model(DEVICE& device, MODEL& model, const std::string& name, const std::string& path){
        using TI = typename DEVICE::index_t;
        persist::backends::tar::Writer writer;
        persist::backends::tar::WriterGroup<persist::backends::tar::WriterGroupSpecification<TI, decltype(writer)>> root{"", &writer};
        auto group = create_group(device, root, name.c_str());
        save(device, model, group);
        finalize(device, writer);
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(writer.buffer.data(), writer.buffer.size());
    }
    template <typename DEVICE, typename MODEL>
    void load_model(DEVICE& device, MODEL& model, const std::string& name, const std::string& path){
        using TI = typename DEVICE::index_t;
        std::ifstream file(path, std::ios::binary);
        if(!file){
            throw std::runtime_error("Cannot open checkpoint " + path);
        }
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        persist::backends::tar::ReaderGroup<persist::backends::tar::ReaderGroupSpecification<TI>> root{"", {bytes.data(), bytes.size()}};
        auto group = get_group(device, root, name.c_str());
        if(!load(device, model, group)){
            throw std::runtime_error("Checkpoint does not match the model: " + path);
        }
    }
}
