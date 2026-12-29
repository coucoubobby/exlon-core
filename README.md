Check https://sites.google.com/view/exlon-compute for a deeper overview.

Model's are not GGUF and not standard, so they need to have their own .c loader.
hrwi-cli and hrwi-server are coming in .c files that can be then compiled using cc.
No prebuilt binary, the code will be small.

models come in .hruf (HRWI Universal Format, a nod to GGML Universal File)

# Quick update, 29th of December 2026

`hrwi-server` got dropped — everything is in the CLI. New .hrbf format, for Block Floating Point, .hruf still supported but limited (ternary quantization).

# Quick refreshing on how the architecture should work

A fixed size oscillator state that rotates depending on input (for parity) during inference to stop eliminate KV cache. Training memory is also eliminated by using eligibility trace instead of back propagation through time, and chunked training for models that do not fit fully in RAM whatsoever. It doesn't have transformer blocks or layers but has embeddings. The tokenizer works by chunking data LIKE a tokenizer into a vocab, but it's natively multimodal without training a seperate HRWI encoder/decoder — text, audio, images and even executables are all the same to it, just different structures.

# How to compile

In Linux: `gcc -O3 -mfpu=neon -march=native -o hrwi-cli hrwi-cli.c -lm`
Others: please search how to compile one, I am sorry I didn't check.

# How to use
**Doing `./hrwi-cli` with no arguments will start up a loop so running commands is easier, you can still do zero shot requests like `./hrwi-cli run model.hrbf/model.hruf`**

`train`: this trains an HRWI *base* (autocompletion) model, with parameter count, batch size, learning rate, step count, thread count, device (GPU or CPU or hybrid), sequence length, etc. Check pointing for runs work too, with `--checkpoint yes/no --every N --resume`. Leaving essential hyperparameters undefined will use a default template tuned for *small* models in the Thousands of Parameters range, unreliable for anything bigger at all.
`tokenize`: define a vocab with `--vocab N`, shows token count and friends
`web`: like `server`, it starts an endpoint WITH a chat interface
`server`: start an endpoint with optional bearer key for auth, with openAI compatible endpoint style
`gpucheck`: check for Nvidia driver, for training
`measure`: show metrics for a specific model
`qlora`: this fine tunes a BASE HRWI model into a chat model, with only support being JSONL, Parquet or CSV.
`ctrain`: chunked training to not load all of the model at once during training
`mcp`: MCP server for Claude Desktop, Cursor, etc.
`run`: run an HRWI model, with system prompt, seed, temperature, top_k, and context-size (user defined so the user pays memory cost upfront, but doesn't grow)
For more, do `help` in the loop for explanation and examples.
