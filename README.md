# October 2025 (pre-release v0.0.5)

![image](banner.png)


# sweeper.py

The `sweeper` package solves the overhead of running large-scale parameter sweeps.

## Command-Line Interface
![image](demo_car_sweep.png)

Example of an executed parameter sweep using `sweeper`. The API dynamically detects the sweep and sets up your simulation-to-inference pipeline.

## Motivating Example

Our goal is to use run a sweep across the paramater space of a simulation model and run inferences on the simulated datasets.

To this end, we define:

```py
class Simulation:
    def run(params):
        return dataset

class Inference:
    def run(dataset):
        return result
```

Now, to run a single simulation and inference, we define the parameters of the simulation:

```py
@dataclass
class Parameters:
    N: int = 100
    mu: float = 0.0
    sigma: float = 0.1
```

### Manual Parameter Sweeps

To perform multiple simulations and inferences (a parameter sweep), we must now manually specify, e.g.

```py
# tedious looping mechanisms
for N in [50, 100, 200]:
    for mu in range(5):
        params = Parameters(N, mu)
        df = Simulation.run(params)
        res = Inference.run(df)

        # overhead is caused by intermediary saves and plots
        save(res)
        plot(res)
```

### Automatic Parameter Sweeps using `sweeper.py`

Sweeper automates the overhead of parameter sweeps dynamically. First, expose your created simulation and inference classes to the API:
```py
from sweeper import registries

@registries.add_simulation("sim_label")
class Simulation:
    ...

@registries.add_inference("inf_label")
class Inference:
    ...
```

To define a parameter sweep, define any iterable object in the parameters class:
```py
@registries.add_sweep("sweep_a")
class Parameters:
    N: int = [50, 100, 200]
    mu: float = range(5)
    sigma: float = 0.1
```

The API now dynamically builds simulation-to-inference pipelines:

```py
sweeper = Sweeper("sweep_a", "sim_label", "inf_label")
df = sweeper.run()

# overhead is solved by robust and dynamic data handling
sweeper.show()
sweeper.save("/path")
```