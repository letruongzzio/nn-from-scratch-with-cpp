# Applications

The library `nn` is independent of applications. This directory is intentionally empty of application code until the team creates a task. MNIST is the planned first application; the second application is undecided.

For a new app, create `apps/<name>/main.cpp` and a README, plus dataset/preprocessing files as needed. Document dataset source, model, execution instructions, metrics and CPU budget. Add an executable in CMake and link it to `nn`. Keep task-specific code here. Use standard-library-only code unless the instructor approves an exception for visualization.
