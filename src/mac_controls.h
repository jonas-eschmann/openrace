#pragma once
#include <memory>
#include <string>

class Deadman{
    struct State;
    std::unique_ptr<State> state;
public:
    explicit Deadman(const std::string& name);
    ~Deadman();
    bool held() const;
};

class MacRadio{
    struct State;
    std::unique_ptr<State> state;
public:
    explicit MacRadio(const std::string& name);
    ~MacRadio();
    bool axis(int number, float& value) const;
};
