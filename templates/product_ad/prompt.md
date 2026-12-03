# product_ad — shot-list guide for Antigravity

1. Put 1–3 clean product photos into `projects/<id>/refs/` and list them under the `product`
   character's `refs` (do not generate the product — real photos keep it accurate).
2. 3–5 shots: hero → benefit(s) → lifestyle/use → CTA (`overlay: {kind: cta}`).
3. Product shots use `mode: ingredients` with `refs: [product]`.
4. Prompts: commercial lighting vocabulary (softbox, rim light, gradient backdrop, macro), end with
   `no text`; never ask Veo to render the brand name or logo — branding is added in post from
   `assets/brand/`.
5. Voiceover: one benefit per shot, ≤ 14 words, final shot = offer + CTA.
