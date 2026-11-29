"""Entry point only: the plugin is drawing_extraction.kernels.vllm_plugin (on PYTHONPATH)."""


def register() -> None:
    from drawing_extraction.kernels.vllm_plugin import register as _register

    _register()
