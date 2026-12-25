#include "cuda_check.h"
#include "json_layout.h"
#include "tokenizer.cuh"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>

namespace py = pybind11;

namespace {
using gbpe::check_cuda;
using gbpe::max_scalars;
constexpr uint32_t KiB = 1024;
constexpr uint32_t MiB = 1024 * KiB;
constexpr uint32_t short_scalars = 32 * KiB;
constexpr std::array<uint32_t, 7> capacities = {
    gbpe::tiny_capacity, 8 * KiB, 32 * KiB, 128 * KiB, 512 * KiB, 2 * MiB, 4 * MiB,
};

gbpe::NormalizationTables load_tables(gbpe::NormalizerKind kind, const py::tuple& tables) {
    if (kind == gbpe::NormalizerKind::None) {
        if (!tables.empty())
            throw std::invalid_argument("Unexpected normalization tables");

        return {};
    }

    if (tables.size() != 2)
        throw std::invalid_argument("Missing NFC tables");

    using Array = py::array_t<uint32_t, py::array::c_style>;
    auto decompositions = tables[0].cast<Array>();
    auto pairs = tables[1].cast<Array>();
    constexpr auto decomposition_width = sizeof(gbpe::Decomposition) / sizeof(uint32_t);
    constexpr auto composition_width = sizeof(gbpe::Composition) / sizeof(uint32_t);
    if (decompositions.ndim() != 2 || decompositions.shape(0) != gbpe::unicode_size ||
        decompositions.shape(1) != decomposition_width)
        throw std::invalid_argument("Invalid NFC decomposition table");

    if (pairs.ndim() != 2 || pairs.shape(0) < 1 || pairs.shape(0) > gbpe::unicode_size ||
        pairs.shape(1) != composition_width)
        throw std::invalid_argument("Invalid NFC composition table");

    return {decompositions.data(), pairs.data(), static_cast<int>(pairs.shape(0))};
}

struct Workspace {
    std::mutex mutex;
    gbpe::Normalizer normalizer;
    gbpe::TokenizerCtx context;

    Workspace(const gbpe::VocabPack& vocabulary, const gbpe::NormalizationTables& tables,
              uint32_t capacity)
        : normalizer(tables, capacity / 4), context(vocabulary, capacity) {}
};

class Tokenizer {
    gbpe::NormalizationTables normalization;
    gbpe::DeviceVocabulary vocabulary;
    std::array<std::unique_ptr<Workspace>, capacities.size()> workspaces;
    std::unique_ptr<Workspace> short_expansion;
    std::atomic<bool> healthy{true};
    int device;

    Tokenizer(const gbpe::HostVocab& host, const py::tuple& tables)
        : normalization(load_tables(host.normalizer_kind, tables)), vocabulary(host) {
        check_cuda(cudaGetDevice(&device));

        for (size_t i = 0; i < capacities.size(); ++i)
            workspaces[i] =
                std::make_unique<Workspace>(vocabulary.pack, normalization, capacities[i]);

        // An expanded short prompt must never wait for a long prompt's graph.
        if (normalization.table) {
            constexpr auto capacity = 4 * gbpe::max_decomposition * short_scalars;
            short_expansion = std::make_unique<Workspace>(vocabulary.pack, normalization, capacity);
        }
    }

  public:
    Tokenizer(const std::string& asset, const py::tuple& tables)
        : Tokenizer(gbpe::load_vocabulary(asset), tables) {}

    std::vector<uint32_t> encode(const std::u32string& text) {
        require_healthy();

        if (text.size() > max_scalars)
            throw std::length_error("GPU input too long");

        if (text.empty())
            return {};

        static_assert(capacities.back() >= 4 * max_scalars);
        const auto fit = std::lower_bound(capacities.begin(), capacities.end(), 4 * text.size());

        try {
            return run(*workspaces[fit - capacities.begin()], text);
        } catch (const gbpe::NfcCapacity&) {
            // Canonical decomposition can expand beyond four bytes per scalar.
            if (*fit == capacities.back())
                throw;

            if (text.size() <= short_scalars && short_expansion)
                return run(*short_expansion, text);

            return run(*workspaces.back(), text);
        }
    }

  private:
    std::vector<uint32_t> run(Workspace& workspace, const std::u32string& text) {
        std::lock_guard<std::mutex> lock(workspace.mutex);
        require_healthy();

        try {
            int current;
            check_cuda(cudaGetDevice(&current));
            if (current != device)
                throw gbpe::DeviceError("Incorrect GPU for encoder");

            auto ids = workspace.context.encode(text, workspace.normalizer);
            require_healthy();
            return ids;
        } catch (const gbpe::DeviceError&) {
            healthy = false;
            throw;
        }
    }

    void require_healthy() const {
        if (!healthy)
            throw gbpe::DeviceError("GPU tokenizer requires restart");
    }
};
} // namespace

PYBIND11_MODULE(_native, m) {
    py::register_exception<gbpe::DeviceError>(m, "DeviceError", PyExc_RuntimeError);
    m.attr("SHORT_SCALARS") = short_scalars;
    m.attr("MAX_SCALARS") = max_scalars;

    auto layout = m.def_submodule("json_layout");
    layout.attr("MAX_TOKEN_BYTES") = gbpe::MAX_TOKEN_BYTES;
    layout.attr("RECORD_BYTES") = sizeof(json::Record);
    layout.attr("CONTEXTS") = json::context_count;
    layout.attr("STATE_WORDS") = json::state_words;
    layout.attr("SNAPSHOT_WORDS") = json::snapshot_words;
    layout.attr("SCRATCH_WORDS") = json::scratch_words;

    py::class_<Tokenizer>(m, "Tokenizer")
        .def(py::init<const std::string&, const py::tuple&>(), py::arg("asset"),
             py::arg("tables") = py::tuple())
        .def("encode_device", &Tokenizer::encode, py::call_guard<py::gil_scoped_release>());
}
