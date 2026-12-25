// Exercise the shared byte scan with the same exclusive prefix sum used on the GPU.
#include "codepoints.h"

#include <array>
#include <cassert>
#include <numeric>

using namespace gbpe;

int main() {
    // A literal, long s, its Unicode neighbor, then digits in separate windows.
    const uint8_t text[] = {'<', '>', 0xC5, 0xBF, 0xC5, 0xBE, '1', '2'};
    const TextHeader header{std::size(text), 2, {0, 7, 8}};
    constexpr uint32_t capacity = 10;
    uint32_t count = 0;
    const TextInput input{text, &header, capacity, &count};

    uint32_t owners[capacity] = {1, 1};
    uint32_t starts[capacity + 1]{}, indices[capacity + 1]{}, scalars[capacity]{};
    uint8_t classes[capacity]{};
    const ByteScan bytes{starts, classes, scalars, indices};

    for (uint32_t i = 0; i < capacity; ++i)
        bytes.classify(i, input, owners, false);
    std::exclusive_scan(starts, starts + capacity + 1, indices, 0u);

    uint8_t kinds[capacity]{}, leading[capacity]{};
    uint32_t positions[capacity]{}, first[capacity]{}, seeds[capacity]{}, values[capacity]{};
    const Codepoints output{kinds, positions, leading, first, seeds, values};

    for (uint32_t i = 0; i < capacity; ++i)
        output.gather(i, input, bytes, true);

    assert(count == 5);
    assert(kinds[0] == CLS_ADDED && positions[1] == 2);
    assert(leading[1] == 's' && values[1] == 0x017F);
    assert(leading[2] == 0xC5 && values[2] == 0x017E);
    assert(first[3] == 0 && seeds[3] == 0);
    assert(first[4] == 4 && seeds[4] == 4);
}
