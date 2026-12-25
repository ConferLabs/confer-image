# Native tokenizer tests

The CUDA encoder is derived from [GraphTok](https://github.com/Msiavashi/GraphTok/tree/8bd40e1e9d09cc684f2579415072db9516e36b3b).
See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Run these tests from the image repository root. They use the host compiler
and do not require a GPU.

## Merge order and token output

```sh
tmp=$(mktemp -d)
for test in merge_round token_output; do
    c++ -std=c++20 -O1 -fno-omit-frame-pointer -fsanitize=address,undefined \
        -Igpu-tokenizer/native/src "gpu-tokenizer/tests/$test.cpp" -o "$tmp/$test" || exit 1
    UBSAN_OPTIONS=halt_on_error=1 "$tmp/$test" || exit 1
done
```

## Allocation and copy failures

Requires Linux, CUDA headers and `nlohmann-json3-dev`. Set `VLLM_MODEL` to
a directory containing `tokenizer.json`.

```sh
tmp=$(mktemp -d)
g++ -std=c++17 -O1 -fno-omit-frame-pointer -fsanitize=address,undefined \
    -I/usr/local/cuda/include -Igpu-tokenizer/native/src \
    gpu-tokenizer/native/src/{vocab,device_vocab}.cc gpu-tokenizer/tests/vocab_faults.cpp \
    -o "$tmp/vocab-faults"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    "$tmp/vocab-faults" "$VLLM_MODEL/tokenizer.json"
```

## Byte classification and split boundaries

Use the `tokenizers` version in [build.lock](../build.lock).
For rank tables, replace `tokenizer.json` with `tiktoken.model`.

```sh
cd gpu-tokenizer
tmp=$(mktemp -d)
python3 native/tools/gen_class_table.py "$tmp/gbpe_class_table.h"
c++ -std=c++17 -O2 -I"$tmp" -Inative/src tests/codepoints.cpp -o "$tmp/codepoints"
"$tmp/codepoints"
g++ -std=c++17 -O2 -shared -fPIC -I"$tmp" -Inative/src \
    tests/boundaries.cpp -o "$tmp/boundaries.so"
PYTHONPATH=. python3 tests/boundaries.py "$VLLM_MODEL/tokenizer.json" "$tmp/boundaries.so"
```
