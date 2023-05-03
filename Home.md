# Welcome to the MRCV wiki!

## Here you can peruse the sidebar for information (steps) on how to run the code.
## This wiki is meant to address any issues you might have – especially for beginners who are trying to get this working and are stuck.

At the same time that MRCV is the title of the musical work, it is the name of the code repository that accompanies said musical work. The main purpose of this work is to introduce the non-technical &| non-machine-learning-ai people to AI/ML (artificial intelligence/machine learning [used interchangeably in this case]). 

We present a number of use cases that is encompassed within the scope/remit of this codebase. As a first-pass, we will describe the use-cases before going in depth in further sections.

- **Music Generation**
   - Done through MIDI (currently, MUSIC-TO-SCORE is still underconstruction)
- **Sampler Instrument Procedural Generation (Sound Design)**
   - Two choices here, the first being the ability to generate 128 different sounds to fill up the sampler instrument.
   - The second choice is to fill up the sampler instrument by pitch-shifting one sound in order to get 127 different notes.
   - The sampler instrument generated is a [Decent Sampler Instrument](https://www.decentsamples.com/product/decent-sampler-plugin/).
- **Realtime Audio-to-Audio Generation (VST/AU plugin)**
  - In this case, the user is able to train a REALTIME-CAPABLE (audio rate inferencing) to be used in a plugin. (cf. `waveform-gen-plugin`)
- **Neural Wavetable Generation through frequency features**
  - We generate a wavetable using frequency information.
  - This is then used as a wavetable/granular synthesiser and pitchshifted to fit 127 notes.
- **Procedural Score Generation**
  - This is done through the `./genere/` part of the codebase.


Feel free to read the [paper](https://tinyurl.com/3adsxybz) for further formal clarification on any of the topics within. 

Also feel free to watch the workshop/mini-showcase at on [Youtube](https://www.youtube.com/watch?v=VjuqjSp21Nw)