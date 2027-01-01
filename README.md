# Twin Paws

Add a photo of your dog or cat. Twin Paws finds lookalike pets, puts the ones likely to wait longest first, and helps you help one. Everything runs in the browser.

**Live demo:** https://aap0410.github.io/twin-paws/

The pets in this demo are openly licensed photos, not animals in a shelter. Their listing details are made up, and pledges are simulated. No money moves.

## Run it

```
python -m http.server 8765
```

Open http://localhost:8765/. It needs to be served, not opened as a file.

## What is here

| File | What it does |
|---|---|
| `app.js` | Loads the model, turns the photo into 64 numbers, searches, orders by likely wait |
| `give.js` | The simulated pledge and the share card |
| `model.json` | The wait model's points and the dog, cat or neither check |
| `shard/` | The encoder, 32 bytes per pet, photos and credits |
| `selftest.json` | A stored search the page repeats on every load to check itself against Python |

## Connect a real shelter

`give.js` has one setting for the shelter's own giving page. The pet number, amount and frequency are added to the link. The shelter's page must check them against its own list, because anyone can edit a link. Twin Paws never sees card details.

## Limits

- The wait estimate is a pattern learned from past PetFinder.my listings, not a promise.
- Looking alike says nothing about temperament or fit.
- None of the competition's data is in this repository, only the model's 16 published numbers.

## Licences

- **Code:** MIT.
- **Photos:** CC BY 2.0, from Open Images. The MIT licence does not cover them. They were cropped and resized. `shard/meta.json` gives each photographer and source link, and the page shows them beside each photo.
- **Encoder:** derived from the `mobilenetv2_100` weights in the `timm` library (Apache 2.0), reduced and quantised.
- **Runtime:** ONNX Runtime Web (MIT), loaded from jsDelivr.
