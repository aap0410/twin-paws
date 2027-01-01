# Results

Measured inside Kaggle on the PetFinder.my AI Fur Good data: 14,652 dogs and cats with a photo, 2,000 held-out searches. Pets from the same rescuer never count as a match. None of that data is in this repository.

## Who gets the three featured spots

| How the three are chosen | Still waiting after 100 days | 95% interval | Share a colour |
|---|---|---|---|
| Random pets | 27.8% | 26.6 to 29.0 | 67% |
| Closest three by looks | 26.6% | 25.5 to 27.8 | 83% |
| Twin Paws, points model (used in the demo) | 42.0% | 40.6 to 43.4 | 81% |
| Twin Paws, full model | 44.3% | 42.9 to 45.7 | 82% |

Ordering by need lowers the exact breed match for named breeds from 15% to 9%.

## Does it find lookalikes?

Share of the top five that match:

| Test | Twin Paws | Colour matcher | Commonest breed | Random |
|---|---|---|---|---|
| A shared colour | 82% | 69% | 67% | 67% |
| Same breed, 92 named breeds counted equally | 6% | 1% | 2% | 1% |
| Same breed, named breeds only | 15% | 2% | 15% | 2% |
| Same breed, all pets | 51% | 44% | 63% | 44% |

The lead over "always show the commonest breed" on exact breed is not statistically settled (3.9 points, 95% interval -0.1 to 7.8).

## Size

A first visit to this demo downloads about 5.2 MB, including about 2.5 MB of AI runtime. Each search then loads about 0.1 MB of photos.

## Not shown

Whether this raises money or shortens anyone's wait. That needs a live test.
