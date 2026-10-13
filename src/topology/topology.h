#ifndef TOPOLOGY_TOPOLOGY_H_
#define TOPOLOGY_TOPOLOGY_H_

#include <array>
#include <string>
#include <vector>

struct Topology {
    int n{0};           // 全体系原子数, 不因截断改变
    int necessary_n{0}; // 前缀长度; 数组、坐标、力、通道 num_atoms 都是它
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

#endif // TOPOLOGY_TOPOLOGY_H_
