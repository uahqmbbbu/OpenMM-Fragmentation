#ifndef ENTRANCE_TOPOLOGY_H_
#define ENTRANCE_TOPOLOGY_H_

// Topology 数据结构定义, 独立成头以便 client 侧使用:
// 本头不依赖 OpenMM, 可安全进入只链接 libtorch 的 client。

#include <array>
#include <string>
#include <vector>

struct Topology {
    int n{0};
    std::vector<int> index;
    std::vector<int> res_idx;
    std::vector<std::string> res_name;
    std::vector<int> type;
    std::vector<double> charge;
    std::vector<double> epsilon;
    std::vector<double> sigma;

    std::vector<std::array<int, 2>> expair;
    std::vector<double> expair_charge_prod;
    std::vector<double> expair_epsilon;
    std::vector<double> expair_sigma;

    std::vector<std::string> names;
    std::vector<std::string> chain;
};

#endif // ENTRANCE_TOPOLOGY_H_
