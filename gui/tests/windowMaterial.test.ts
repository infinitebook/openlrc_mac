import { describe, expect, it } from "vitest";

import { getWindowMaterialOptions } from "../src/main/windowMaterial.js";

describe("getWindowMaterialOptions", () => {
  it.each(["light", "dark"] as const)("uses native macOS Vibrancy in %s mode", (theme) => {
    expect(getWindowMaterialOptions("darwin", theme)).toEqual({
      transparent: true,
      backgroundColor: "#00000000",
      vibrancy: "under-window",
      visualEffectState: "active",
      roundedCorners: true,
      hasShadow: true,
    });
  });

  it("keeps an opaque light fallback outside macOS", () => {
    expect(getWindowMaterialOptions("win32", "light")).toEqual({
      backgroundColor: "#F6F8FB",
    });
  });

  it("keeps an opaque dark fallback outside macOS", () => {
    expect(getWindowMaterialOptions("linux", "dark")).toEqual({
      backgroundColor: "#242424",
    });
  });
});
