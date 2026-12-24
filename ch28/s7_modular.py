from diffusers.modular_pipelines import (
    InputParam, ModularPipelineBlocks, OutputParam,
    StableDiffusionXLAutoBlocks)


class HouseStyle(ModularPipelineBlocks):
    """Adds the shop's catalog style to any prompt."""
    @property
    def inputs(self):
        return [InputParam("prompt", required=True)]

    @property
    def intermediate_outputs(self):
        return [OutputParam("prompt")]

    def __call__(self, components, state):
        block = self.get_block_state(state)
        block.prompt += ", isolated on a plain gray studio backdrop"
        self.set_block_state(state, block)
        return components, state


style = HouseStyle().init_pipeline()         # no weights at all
print(style(prompt="a green dome tent", output="prompt"))

blocks = StableDiffusionXLAutoBlocks()       # definitions only
flows = blocks.available_workflows
print(len(flows), "workflows, among them", ", ".join(flows[:3]))
blocks.sub_blocks.insert("style", HouseStyle(), 0)
print("blocks:", " ".join(blocks.sub_blocks))
print("components it expects:", len(blocks.expected_components))
