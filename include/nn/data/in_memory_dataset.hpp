#ifndef NN_DATA_IN_MEMORY_DATASET_HPP
#define NN_DATA_IN_MEMORY_DATASET_HPP

#include "nn/data/dataset.hpp"
#include <vector>

namespace nn {
using namespace std;

/** @brief Dataset backed by a vector of samples. */
class InMemoryDataset : public Dataset {
private:
    vector<Sample> samples_;

public:
    /**
     * @brief Copies samples into the dataset.
     * @param samples Input collection.
     */
    InMemoryDataset(const vector<Sample>& samples);

    /** @copydoc Dataset::size */
    size_t size() const;

    /** @copydoc Dataset::get */
    Sample get(size_t index) const;
};

} // namespace nn

#endif
