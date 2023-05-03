# For all the code, you can click the run cell button to get the code to run
![Screenshot 2023-05-03 at 12 41 01 PM](https://user-images.githubusercontent.com/80570830/235834012-f69c3095-30ea-4c18-bee8-1b3346811d69.png)


The following code imports a bunch of classes and libraries, if you do not need to edit this, it is suggested that you leave it as is.

```python
# %%
import os
from pprint import pprint

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from classes.DataAccessor import get_data_for_composer, get_list_of_composers, load_data
from classes.DataIngester import Ingester
from classes.ModelCreator import Creator
from classes.DataGenerator import Generator

tf.config.run_functions_eagerly(True)
```

This section loads the MAESTRO v3 `.csv` file. We can access this as main data. 
```python
main_data = load_data("./data/maestrov3.csv")
composers = get_list_of_composers(main_data)
```

You can uncomment this next line to print the list of composers to see which composers are available for you to choose from. The way to do this is to click so that the cursor (blinking vertical bar) is over the line of code you need. And hit `CMD + /`(Mac) or `Ctrl + /` (Windows).
```python
# print(*composers, sep="\n")
```

We will need to gather our dataset from the loaded full dataset and filter data from a set of composers, this is done by replacing `["Handel", "Medtner"]` with `["<composer1>", "<composer2>", ...]`.
```python
midi_data = get_data_for_composer(main_data, ["Handel", "Medtner"])
startTimes = midi_data[:, 0]
endTimes = midi_data[:, 1]
pitches = midi_data[:, 2]
velocities = midi_data[:, 3]
durations = np.round(midi_data[:, 4], 3)
```

This is where you set the "memory" of the neural network. How much memory determines how far the neural network will be able to see into the past. Change the ```MEMORY = <your value>```
```python
MEMORY = 32
startTimesIn, startTimesOut = Ingester().ingest_midi_for_neural_net1_ROLLFUNCTION(
    startTimes, MEMORY
)
pitchesIn, pitchesOut = Ingester().ingest_midi_for_neural_net1_ROLLFUNCTION(
    pitches, MEMORY
)
velocitiesIn, velocitiesOut = Ingester().ingest_midi_for_neural_net1_ROLLFUNCTION(
    velocities, MEMORY
)
durationsIn, durationsOut = Ingester().ingest_midi_for_neural_net1_ROLLFUNCTION(
    durations, MEMORY
)
```

This constructs our neural network. Here you can change the `params_multiplier=<your value>` option to a bigger number. Note however that a bigger number will require more computational resources to train. 
```python
model = Creator().createModelForNeuralNet1(MEMORY, params_multiplier=10)
```


This is where we will start training the neural network model using the `model.fit` function. The model.fit in this case might look abit scary but it's just a lot of parameters. The important thing is that we are feeding the model the input and expecting output data of a certain structure.
```python
early_stopping = Creator().createEarlyStopper()
model.fit(
    {
        "startTimes": startTimesIn,
        "pitches": pitchesIn,
        "velocities": velocitiesIn,
        "durations": durationsIn,
    },
    {
        "outputStartTimes": startTimesOut,
        "outputPitches": pitchesOut,
        "outputVelocities": velocitiesOut,
        "outputDurations": durationsOut,
    },
    epochs=50,
    batch_size=1000,
)
```

We use built in tensorflow save model function as RTNeural is not necessary for this model. Hit "Run Cell" on this line if you would like to save your neural network for later use. You can change the name by replacing the ".../neural_net1.h5" to another name like ".../your_custom_name.h5". It is important to make sure you avoid using spaces.
```python
model.save("saved_models_h5/neural_net1.h5")
```
If you have already trained your model, you can load the model weights and skip the training step. Remember to change ".../neural_net1.h5" to the name of your model like ".../your_custom_name.h5".
```python
model = tf.keras.models.load_model("saved_models_h5/neural_net1.h5")
print("Model Weights Loaded!")
```
Here we tell the neural network to write more music for us. How this works is, with the current chunk of memory that it last used, predict the next note's parameters (start time, pitch, velocity, duration). We append that note to the last note of the block of memory and remove the first note that was in that block. Here is a simple text based illustration using a block of memory with 32 values.
current block of memory [1, 2, 3, 4, ..... 32] -> infer/predict next note of this sequence -> append new note and remove 1st note -> current block of memory [2, 3, 4, 5, ... 32, NEWNOTE1]

Here we can also change the last number (in this case 100) in the block to tell the model to compose more notes for us.
```python
outputArray = Generator().continuePieceUsingNeuralNet1(
    model, startTimesIn[-1], pitchesIn[-1], velocitiesIn[-1], durationsIn[-1], 100
)
# %%
plt.plot(outputArray[:, 1])
# %%
```
This last block of code saves our output (a stack of new notes) to a midi file. Change ".../NeuralNet1_output.mid" to your own name if you wish to do so.
```python
pathForMidi = "../neural_nets/output_midi/NeuralNet1_output.mid"
Generator().saveArrayAsMidi(outputArray, pathForMidi)
```

