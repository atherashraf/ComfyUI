import { app } from "../../scripts/app.js";

function snapTo(val, step) {
  return Math.max(step, Math.min(8192, Math.round(Number(val) / step) * step));
}

function setWidgetVisible(widget, visible) {
  if (!widget) return;
  if (widget._origType === undefined) {
    widget._origType = widget.type;
    widget._origComputeSize = widget.computeSize;
  }
  if (visible) {
    widget.type = widget._origType;
    widget.computeSize = widget._origComputeSize;
    widget.hidden = false;
  } else {
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.hidden = true;
  }
}

function getConnectedImage1Size(node) {
  const inputSlot = node.inputs?.find((inp) => inp.name === "image_1");
  if (!inputSlot || inputSlot.link == null) return null;
  const link = app.graph.links?.[inputSlot.link];
  if (!link) return null;
  const originNode = app.graph.getNodeById(link.origin_id);
  if (!originNode) return null;

  const wWidget = originNode.widgets?.find((w) => w.name === "width");
  const hWidget = originNode.widgets?.find((w) => w.name === "height");
  if (wWidget && hWidget && Number(wWidget.value) > 0 && Number(hWidget.value) > 0) {
    return { width: Number(wWidget.value), height: Number(hWidget.value) };
  }

  const img = originNode.imgs?.[0];
  if (img && img.naturalWidth && img.naturalHeight) {
    return { width: img.naturalWidth, height: img.naturalHeight };
  }
  return null;
}

function syncScaledDimensionsToWidgets(node, step) {
  const sizeModeWidget = node.widgets?.find((w) => w.name === "size_mode");
  const scaleWidget = node.widgets?.find((w) => w.name === "scale");
  const widthWidget = node.widgets?.find((w) => w.name === "width");
  const heightWidget = node.widgets?.find((w) => w.name === "height");

  if (!sizeModeWidget || !scaleWidget || !widthWidget || !heightWidget) return;
  if (sizeModeWidget.value !== "scaled") return;

  const scaleVal = Number(scaleWidget.value ?? 1.0);
  const connected = getConnectedImage1Size(node);
  const baseKey = connected ? `${connected.width}x${connected.height}` : "manual";

  if (node._baseDimKey !== baseKey) {
    node._baseDimKey = baseKey;
    node._baseWidth = connected ? connected.width : Number(widthWidget.value || 1024);
    node._baseHeight = connected ? connected.height : Number(heightWidget.value || 1024);
  }

  widthWidget.value = snapTo(node._baseWidth * scaleVal, step);
  heightWidget.value = snapTo(node._baseHeight * scaleVal, step);
}

function updateDynamicWidgets(node, step) {
  const sizeMode = node.widgets?.find((w) => w.name === "size_mode")?.value ?? "scaled";
  const operation = node.widgets?.find((w) => w.name === "operation")?.value ?? "generate_edit";

  const scaleWidget = node.widgets?.find((w) => w.name === "scale");
  const widthWidget = node.widgets?.find((w) => w.name === "width");
  const heightWidget = node.widgets?.find((w) => w.name === "height");
  const anchorWidget = node.widgets?.find((w) => w.name === "anchor");

  setWidgetVisible(scaleWidget, sizeMode === "scaled");
  setWidgetVisible(widthWidget, true);
  setWidgetVisible(heightWidget, true);
  setWidgetVisible(anchorWidget, operation === "outpaint");

  syncScaledDimensionsToWidgets(node, step);

  const computed = node.computeSize();
  node.setSize([Math.max(460, computed[0]), computed[1]]);
  app.graph.setDirtyCanvas(true, true);
}

const NODE_STEPS = {
  DAFlux2AllInOneNode: 16,
  DASDXLAllInOneNode: 8,
};

app.registerExtension({
  name: "DA.AllInOne.PromptSize",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const step = NODE_STEPS[nodeData.name];
    if (!step) return;

    const previous = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = previous?.apply(this, args);

      const prompt = this.widgets?.find((w) => w.name === "prompt");
      if (prompt) {
        const old = prompt.computeSize;
        prompt.computeSize = function (width) {
          const size = old?.call(this, width) ?? [width, 0];
          return [size[0], Math.max(220, size[1])];
        };
        if (prompt.inputEl) prompt.inputEl.style.minHeight = "220px";
      }

      for (const name of ["size_mode", "scale", "operation"]) {
        const widget = this.widgets?.find((w) => w.name === name);
        if (widget) {
          const origCallback = widget.callback;
          const self = this;
          widget.callback = function (value) {
            const res = origCallback ? origCallback.apply(this, arguments) : undefined;
            if (name === "size_mode") {
              self._baseDimKey = null;
            }
            updateDynamicWidgets(self, step);
            return res;
          };
        }
      }

      requestAnimationFrame(() => updateDynamicWidgets(this, step));
      return result;
    };
  },
});