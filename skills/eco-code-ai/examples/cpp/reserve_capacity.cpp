#include <cassert>
#include <cstddef>
#include <iostream>
#include <vector>

std::vector<int> reference(int count) {
    std::vector<int> values;
    for (int i = 0; i < count; ++i) values.push_back(i * 3);
    return values;
}

std::vector<int> optimized(int count) {
    std::vector<int> values;
    if (count > 0) values.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) values.push_back(i * 3);
    return values;
}

int main() {
    const auto before = reference(1000);
    const auto after = optimized(1000);
    assert(before == after);
    std::cout << after.size() << '\n';
}
