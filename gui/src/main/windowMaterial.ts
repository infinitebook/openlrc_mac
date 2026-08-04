import type { BrowserWindowConstructorOptions } from "electron";

import type { AppearanceState } from "../shared/contracts.js";

type WindowMaterialOptions = Pick<
  BrowserWindowConstructorOptions,
  "backgroundColor" | "hasShadow" | "roundedCorners" | "transparent" | "vibrancy" | "visualEffectState"
>;

export function getWindowMaterialOptions(
  platform: NodeJS.Platform,
  effectiveTheme: AppearanceState["effectiveTheme"],
): WindowMaterialOptions {
  if (platform === "darwin") {
    return {
      transparent: true,
      backgroundColor: "#00000000",
      vibrancy: "under-window",
      visualEffectState: "active",
      roundedCorners: true,
      hasShadow: true,
    };
  }

  return {
    backgroundColor: effectiveTheme === "dark" ? "#242424" : "#F6F8FB",
  };
}
