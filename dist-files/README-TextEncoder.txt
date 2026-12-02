Betterer Walk and Run - Text Encoder (optional)

Install this next to Betterer Walk and Run, as a mod of its own, with a mod manager.
It adds SKSE/Plugins/BettererWalkAndRun/text_encoder to the mod and nothing else.

With it installed, the sentences each kind of movement is generated under can
be changed in game (SKSE Menu Framework, Betterer Walk and Run > Prompts) or in
[Prompts] in BettererWalkAndRun.ini. A new sentence is turned into an embedding on
the CPU, in the background, and kept, so each is encoded once. Without it the
mod uses the sentences it comes with.

About 9 GB on disk. While a sentence is being encoded it takes about 8 GB of
memory, and lets go of it afterwards.

This is the text encoder NVIDIA's ARDY model was trained with: LLM2Vec
(McGill NLP) on Meta Llama 3 8B Instruct, exported to ONNX. Built with Meta
Llama 3; its use is under the Meta Llama 3 Community License.
