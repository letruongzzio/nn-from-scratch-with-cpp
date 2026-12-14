#ifndef NN_TRAINING_TRAINER_HPP
#define NN_TRAINING_TRAINER_HPP

#include "nn/data/dataloader.hpp"
#include "nn/losses/loss.hpp"
#include "nn/models/sequential.hpp"
#include "nn/optimizers/optimizer.hpp"

namespace nn {
using namespace std;

/** @brief Runs a standard supervised training loop. */
class Trainer {
public:
    /**
     * @brief Trains the model for one epoch.
     * @param model Model to train.
     * @param loader Training batches.
     * @param loss Objective function.
     * @param optimizer Parameter update rule.
     * @return Mean loss across the epoch.
     */
    double train_epoch(Sequential& model, DataLoader& loader, Loss& loss,
                       Optimizer& optimizer);

    /**
     * @brief Evaluates without updating parameters.
     * @param model Model to evaluate.
     * @param loader Evaluation batches.
     * @param loss Objective function.
     * @return Mean loss across the epoch.
     */
    double evaluate(Sequential& model, DataLoader& loader, Loss& loss);
};

} // namespace nn

#endif
