# StrixFold's documents

New here? Start with [GETTING-STARTED.md](GETTING-STARTED.md).

## Set up

| Page | What it covers |
|---|---|
| [GETTING-STARTED.md](GETTING-STARTED.md) | Two new boxes to a first answer and a benchmark, step by step |
| [AI-SETUP.md](AI-SETUP.md) | The same with an AI coding tool: what it changes, and the lines to give it |
| [HARDWARE.md](HARDWARE.md) | Boxes known to work, their USB4 ports, BIOS notes, power and cooling |
| [BOSGAME-M5.md](BOSGAME-M5.md) | Bosgame M5: BIOS, Debian 13, kernel, ROCm, fans, USB4 links |
| [FRAMEWORK-DESKTOP.md](FRAMEWORK-DESKTOP.md) | Two Framework Desktops on Ubuntu 26.10 |
| [ACEMAGIC-F9A.md](ACEMAGIC-F9A.md) | Acemagic F9A |
| [FEDORA-PODMAN.md](FEDORA-PODMAN.md) | Fedora, with the userspace in a rootless Podman container |
| [VOID-RUNIT.md](VOID-RUNIT.md) | Void Linux with runit |

## Run

| Page | What it covers |
|---|---|
| [BUILD_AND_RUN.md](../tools/dsv41-hip/BUILD_AND_RUN.md) | Every command in order: build, inputs, deploy, serve, check, measure |
| [serve.conf](../tools/dsv41-hip/serve.conf) | Every setting, explained line by line |
| [serve.agents.conf](../tools/dsv41-hip/serve.agents.conf) | The settings to add for agents and daily use |
| [TUNING.md](TUNING.md) | The link between the boxes, power, several chats, pictures |
| [EGPU-CARD.md](EGPU-CARD.md) | One NVIDIA card beside node0: fitting it, the driver, the weight file, and what to do when it fails |
| [DEEPSEEK-1214.md](DEEPSEEK-1214.md) | Serving DeepSeek-V4.1-Flash-1214 |
| [UNCENSORED.md](UNCENSORED.md) | Serving dealignai's fine-tune from the official pack |
| [api.md](api.md) | The server's HTTP API. An upstream page that StrixFold keeps up to date |
| [AGENTS.md](AGENTS.md) | Agent harnesses: tool calls and repeat loops |
| [LOOK-AT-IMAGE.md](LOOK-AT-IMAGE.md) | Pictures through a small local vision model |

## Results

| Page | What it covers |
|---|---|
| [RESULTS.md](RESULTS.md) | Our own measurements, and how we take them |
| [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) | Runs on owners' boxes, and how to add yours |

## Work on the code

| Page | What it covers |
|---|---|
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Building, host tests, and what a pull request needs |
| [SECURITY.md](../SECURITY.md) | How to report a security problem, and what the server does not protect |
| [CHANGES.md](../CHANGES.md) | What StrixFold adds to TensorFold, with credits |
| [tools/dsv41-hip/README.md](../tools/dsv41-hip/README.md) | The port's tools, and its engineering notes |

## From TensorFold

[upstream/](upstream/README.md) keeps TensorFold's own documents. They cover Macs, NVIDIA GPUs and other models, not
StrixFold.
