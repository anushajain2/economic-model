/**
 * Counts of what people use. No cookies, no identity and never anything typed: only the event
 * names and values listed here can be sent, and only if the site was built with an address.
 */

const ADDRESS = process.env.NEXT_PUBLIC_EVENTS_URL;

export type Event =
  | "preset_view"
  | "preset_watched_15s"
  | "control_changed"
  | "run_completed"
  | "trace_opened"
  | "job_card_used"
  | "household_view"
  | "share_link"
  | "share_image"
  | "embed_copied";

export interface Detail {
  leaf?: "data" | "trial" | "reasoning" | "assumption" | "none";
}

export function record(event: Event, detail: Detail = {}): void {
  if (!ADDRESS || typeof navigator === "undefined") return;
  navigator.sendBeacon(ADDRESS, JSON.stringify({ event, ...detail }));
}
