#ifndef NN_DATA_DATALOADER_HPP
#define NN_DATA_DATALOADER_HPP

#include "nn/data/dataset.hpp"
#include <vector>

namespace nn {
using namespace std;

/** @brief A group of samples with a leading batch axis. */
struct Batch {
    Tensor inputs;  ///< Batched inputs.
    Tensor targets; ///< Batched targets.
};

/** @brief Groups samples from a borrowed dataset into batches. */
class DataLoader {
private:
    const Dataset& dataset_;
    size_t batch_size_;
    // TODO: choose indexing, cursor and shuffling state.

public:
    /**
     * @brief Creates a loader.
     * @param dataset Dataset that outlives this loader.
     * @param batch_size Positive number of samples per batch.
     */
    DataLoader(const Dataset& dataset, size_t batch_size);

    /** @brief Starts a new pass over the dataset. */
    void reset();

    /**
     * @brief Reads the next batch, including a possible smaller final batch.
     * @param batch Output batch, modified only on success.
     * @return True if a batch was produced; false at the end.
     */
    bool next(Batch& batch);
};

} // namespace nn

#endif
