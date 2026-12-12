// Node 20+ with jsdom 26 on NODE_PATH. No network, model, or Google Maps calls.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { JSDOM } = require("jsdom");

const source = (file) => readFileSync(join(__dirname, "..", file), "utf8");
const tick = () => new Promise((resolve) => setImmediate(resolve));

function chat(t) {
    const dom = new JSDOM(source("index.html"), {
        url: "http://localhost/", runScripts: "outside-only", pretendToBeVisual: true,
    });
    t.after(() => dom.window.close());
    const { window } = dom;
    let controller;
    const stream = new ReadableStream({ start(c) { controller = c; } });
    window.TextDecoder = TextDecoder;
    window.fetch = async (url) => {
        if (url === "/chat") return new Response(stream);
        if (url === "/auth/config") return new Promise(() => {});
        return Response.json({ threads: [] });
    };
    window.google = {};
    const api = window.eval(`${source("static/chat.js")}
        state.account = {};
        loadMaps = async () => true;
        renderMap = (_, payload) => { window.pins = payload.pins; };
        ({ send, newChat, requestProgress, toolProgress, resultProgress })`);
    return {
        ...api, window,
        query: (selector) => window.document.querySelector(selector),
        end: () => controller.close(),
        async emit(event) {
            const bytes = new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`);
            // Force a split inside frames, including non-ASCII characters.
            for (const b of bytes) controller.enqueue(Uint8Array.of(b));
            await tick();
        },
    };
}

test("request → actual filters → candidates → one confirmed reply with both map pins", async (t) => {
    const ui = chat(t);
    const pending = ui.send("Find 2-bedroom apartments in Chelsea under $4,500");
    const label = () => ui.query('[role="status"]').textContent;
    assert.match(label(), /2-bedroom apartments in Chelsea under \$4,500/);
    await ui.emit({ type: "answer_delta", text: "Draft" });
    const call = { name: "search_listings", index: 1,
        args: { min_beds: 2, max_beds: 2, neighborhood: "Chelsea", max_rent: 4500 } };
    await ui.emit({ type: "tool_start", ...call });
    assert.equal(ui.query(".answer").textContent, "");
    assert.equal(label(), "Searching for 2-bedroom apartments in Chelsea up to $4,500/month…");
    await ui.emit({ type: "tool_end", ...call, result: '{"listings":[{},{},{}]}' });
    assert.match(label(), /3 possible matches for 2-bedroom apartments in Chelsea up to \$4,500/);
    assert.equal(ui.query(".tools-fold").open, false);
    await ui.emit({ type: "answer_delta", text: "Here’s " });
    await ui.emit({ type: "answer_delta", text: "<b>two</b>" });
    assert.equal(ui.query(".answer").textContent, "Here’s <b>two</b>");
    assert.equal(ui.query(".answer b, .cards, .view-toggle"), null);
    await ui.emit({
        type: "done", response: "Here are **two**.", session_id: "test", display: "grid",
        listings: [{ listing_id: "a", lat: 40.7, lng: -74 }, { listing_id: "b" }],
        map: { pins: [{ listing_id: "b", kind: "listing", lat: 40.8, lng: -74 }] },
    });
    await pending;
    assert.equal(ui.query(".answer strong").textContent, "two");
    assert.equal(ui.query(".answer-stream, .tools-label"), null);
    assert.equal(ui.query(".cards").childElementCount, 2);
    ui.query(".view-toggle button:last-child").click();
    await tick();
    assert.equal(ui.window.pins.map((p) => p.listing_id).join(","), "a,b");
});

test("saved preferences, empty searches and commute results use distinct progress", (t) => {
    const ui = chat(t);
    assert.match(ui.requestProgress("More like the ones I saved"), /preferences/);
    assert.equal(ui.requestProgress("Find two 1-bedroom apartments in Chelsea up to $6500. Give the address."),
        "Looking for two 1-bedroom apartments in Chelsea up to $6500…");
    assert.match(ui.toolProgress({ name: "search_listings", args: { max_beds: 0, neighborhood: "SoHo" } }), /studios in SoHo/);
    assert.match(ui.resultProgress({ name: "search_listings", result: '{"listings":[]}' }), /No matches/);
    assert.match(ui.resultProgress({ name: "commute_from_listing", result: '{"listings":[{}]}' }), /commute/);
});

test("parallel tool completions and new generations do not mix drafts or progress", async (t) => {
    const ui = chat(t);
    const pending = ui.send("Compare these commutes");
    const trip = { index: 1, name: "commute_from_listing" };
    const deals = { index: 2, name: "get_deals" };
    await ui.emit({ type: "tool_start", ...trip });
    await ui.emit({ type: "tool_start", ...deals });
    await ui.emit({ type: "tool_end", ...deals, result: '{"listings":[]}' });
    assert.match(ui.query(".tools-label").textContent, /Checking the commute/);
    await ui.emit({ type: "tool_end", ...trip, result: '{"listings":[{}]}' });
    await ui.emit({ type: "answer_delta", text: "Old" });
    await ui.emit({ type: "answer_reset" });
    await ui.emit({ type: "answer_delta", text: "New" });
    assert.equal(ui.query(".answer").textContent, "New");
    await ui.emit({ type: "error", text: "Model unavailable" });
    await pending;
    assert.match(ui.query(".answer").textContent, /Model unavailable/);
    assert.equal(ui.query(".cards"), null);
});

test("an interrupted draft is not presented as a final answer", async (t) => {
    const ui = chat(t);
    const pending = ui.send("Anything cheaper?");
    await ui.emit({ type: "answer_delta", text: "Partial" });
    ui.end();
    await pending;
    assert.match(ui.query(".answer").textContent, /reply ended/);
    assert.equal(ui.query("#send").disabled, false);
});

test("an old stream cannot replace a new chat", async (t) => {
    const ui = chat(t);
    const pending = ui.send("Find studios");
    ui.newChat();
    await ui.emit({ type: "answer_delta", text: "Old" });
    await ui.emit({ type: "done", response: "Old", session_id: "old" });
    await pending;
    assert.equal(ui.query(".turn"), null);
    assert.equal(ui.window.sessionStorage.length, 0);
});
