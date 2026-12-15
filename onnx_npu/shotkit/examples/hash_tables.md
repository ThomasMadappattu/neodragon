# Hash tables in 90 seconds
<!-- subtitle: finding things without searching -->
How does a computer find one word among a million, instantly? With a hash table.

## The idea
A hash function turns a key into a number. That number picks a bucket, and the value lives in that bucket.
```mermaid
flowchart LR
  key(["key: 'cat'"]) --> h[["hash function"]] --> idx["index 3"] --> bucket[("bucket 3: Miso the cat")]
```
<!-- focus: key | h | idx | bucket -->
<!-- badge: O(1) -->

## Collisions
Sometimes two keys land in the same bucket. There are two classic fixes.
- Chaining: each bucket keeps a small list
- Open addressing: try the next free bucket

## Growing
When the table gets too full, it doubles in size and every key is placed again. That is rare, so on average every lookup stays fast.
```mermaid
flowchart LR
  full["load factor above 0.75"] --> grow[["allocate 2x buckets"]] --> rehash["re-insert every key"]
```
<!-- focus: full | grow | rehash -->

## Outro
That's a hash table: compute where it lives, then go straight there.
