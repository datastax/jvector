### `OnDiskGraphIndex.getNodes` Is Safe to Call Concurrently

**Description**

A graph index can be shared between threads, but for the layers above the base layer `OnDiskGraphIndex.getNodes(level)`
listed the nodes through an iterator the index reuses. Callers on several threads advanced the same iterator, so a call
could throw. Compactions that ran at the same time over a shared source graph were affected, as was
`getAverageDegree`. Searches do not list nodes and were not.

Each call now copies the layer's node ids without shared state. The ids and their ascending order are unchanged.

**How to Enable**

No configuration is required.

**Notes**

An index no longer keeps the iterators, so its `ramBytesUsed()` is a few dozen bytes per upper layer smaller.
