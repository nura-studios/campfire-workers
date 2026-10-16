"""Import-time stand-in for torchaudio, on the Qwen session's path only.

ComfyUI's ``comfy.sd`` imports torchaudio at module level for models the
NVFP4 Qwen conditioner never touches (LTX audio VAE, Whisper, Gemma 4), and
torch 2.12 has no torchaudio build. Any actual use raises.
"""


def __getattr__(name):
    raise AttributeError(f"torchaudio.functional.{name}: torchaudio is not installed in the Sol-H3 worker")
