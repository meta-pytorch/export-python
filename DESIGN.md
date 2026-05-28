# Design

Let’s suppose you’ve written an operation in plain PyTorch code, and now you want it to go fast. Inductor is a very quick way to do this, and `torch.compile` makes it easy to quickly see if you will get some benefit.

```python
@torch.compile()
def rms_norm(...):
    ...
```

In many settings, this is very valuable. You get:

- Decent Triton code
- Autotuning
- Backwards

However, this comes with a cost:

- When you run your code at runtime, you have to run the entire PT2 compilation stack.
- By default, `torch.compile` operates on the mode of “trust me, you don’t need to know the details”. But for our more expert users, the compiler may only be used as a stopgap tool to get a decent kernel cheaply, with the optionality to replace it with something handwritten if the need arises. So it is better for inductor compilation to be applied locally, with clear boundaries, and producing an output that can be inspected and analyzed when debugging performance problems. And maybe the user will start with the Inductor generated kernel and then start tuning it!
- `torch.compile` is shipped with PyTorch, but sometimes it may be necessary to get compiler fixes ahead of the PyTorch fix. PyTorch cannot be depended upon if it is a nightly only. So it would be good to have a way to port improvements from later compiler versions to earlier ones.

Here’s a workflow that one of our users implemented: you run `torch.compile` ahead of time. It produces a Python file that is comparable to what you would have written if you had written the kernel by hand. You check it into your codebase and just call it directly, no runtime dependency on `torch.compile`.

This seems like a good user modality! Lots of people do look at Inductor generated Triton kernels and copy paste them out. Let’s formalize this workflow!

## Milestones

We have two concrete users to start.

**Training:** [pytorch/pytorch#181108](https://github.com/pytorch/pytorch/issues/181108) — This user used Inductor to generate XSA forward/backward. Our `torch_export_python` should work for this.

**Inference:** vLLM uses Inductor to fuse things occasionally. For example, in gpt-oss-120b, Inductor generates these kernels:

- `VocabParallelEmbedding` + `input_layernorm`
- `o_proj` output + `post_attention_layernorm`
- MoE output + next layer’s `input_layernorm`
- RoPE: split + cos/sin lookup + rotation

Instead of relying on Inductor to determine fusion groups, we can instead simply generate kernels for these which can be used without depending on Inductor at runtime.

## Implementation Plan

Main thoughts:

- Do it in an annex repo
- Don’t do AOT autograd, wait on the precompile workstream
- Do some sloppy string processing of Inductor output, upstream some codegen tweaks to make things more friendly
- Match the aesthetic preference established in the XSA PoC
- The export function only supports function (not `nn.Module`)
- Eventually, I want Laith’s dynamic spec API

## Details

### Inductor

Milestones:

- Collect a bunch of “kernels” that people like to compile with Inductor

Complications:

- People don’t want to use `async_compile`
- People don’t want to autotune it
- Remove dependence on `torch._inductor.runtime`
  - This is dangerous! Some of the things like `maximum` are important for NaN propagation. Could get rid of runtime if we make Inductor query Triton version and generate differently; or drop old version of Triton.
- They generally want it to look “clean”, e.g., excise useless bindings (DCE)
- Parametrize constants: not quite dynamic, want JIT compilation for different sizes (experiment: check codegen in the dynamic case). Solution: just generate multiple kernels (if people really want to dedupe them, we could have a post-facto deduper that relies on exact syntactic similarity.)

Other follow ups:

- Why doesn’t jongsoo trust the built-in benchmarker in the Inductor generated code?

### AOTAutograd

What makes AOTAutograd complicated?

- Duplicate inputs (different from aliasing; this is *literally* the same Tensor)
- Aliasing
- Mutation
- Subclasses

Non-removable complexity:

- The user may have autograd functions whose forward/backward do have mutation. We need to handle this.

It might be good to eventually replace AOTAutograd entirely with this.

#### General design

We want to generate code like this:

```python
class MyFunction(torch.autograd.Function):
    def forward(ctx, ...):
        ...

    def backward(ctx, ...):
        ...
```

We need to generate the Python on the inside. We can either do it using FX Python codegen or the Inductor Python codegen.
