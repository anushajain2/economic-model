/** Exact counts: each object handles one visitor's requests, or one day's spending, in turn. */

import { DurableObject } from "cloudflare:workers";

const HOUR = 3_600_000;
const DAY = 24 * HOUR;

export class Counter extends DurableObject {
  /** Count a request unless there were already `most` in the last hour. */
  async visit(most: number): Promise<boolean> {
    const now = Date.now();
    const recent = ((await this.ctx.storage.get<number[]>("visits")) ?? []).filter((time) => now - time < HOUR);
    if (recent.length >= most) return false;
    await this.ctx.storage.put("visits", [...recent, now]);
    await this.ctx.storage.setAlarm(now + HOUR);
    return true;
  }

  /** Set money aside before a request, so that requests at the same time can't pass the cap. */
  async reserve(dollars: number, most: number): Promise<boolean> {
    const spent = await this.spent();
    if (spent + dollars > most) return false;
    await this.ctx.storage.put("spent", spent + dollars);
    await this.ctx.storage.setAlarm(Date.now() + 2 * DAY);
    return true;
  }

  /** Replace what was set aside with what was spent. */
  async settle(reserved: number, dollars: number): Promise<void> {
    await this.ctx.storage.put("spent", Math.max(0, (await this.spent()) - reserved + dollars));
  }

  async spent(): Promise<number> {
    return (await this.ctx.storage.get<number>("spent")) ?? 0;
  }

  /** Nothing is kept once it stops counting. */
  override async alarm(): Promise<void> {
    await this.ctx.storage.deleteAll();
  }
}
