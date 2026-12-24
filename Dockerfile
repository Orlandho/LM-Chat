# LM Chat's command line (lmchat) and MCP server (lmchat-mcp) on plain Python, without Omniverse.
# How to build and use it: docs/LINUX_SERVER.md. No registry has this image.

FROM python:3.14-slim-trixie AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY exts/orlandodorival.lm_chat/orlandodorival exts/orlandodorival.lm_chat/orlandodorival
RUN python -m venv --without-pip /opt/lm-chat \
    && pip --python /opt/lm-chat/bin/python install --no-cache-dir .

FROM python:3.14-slim-trixie
COPY --from=build /opt/lm-chat /opt/lm-chat
ENV PATH="/opt/lm-chat/bin:$PATH"
# No name, no home folder and no rights. `docker run --user` can give any other user.
USER 10001:10001
# Mount the folder of the scenes here.
WORKDIR /scenes
CMD ["lmchat", "--help"]
