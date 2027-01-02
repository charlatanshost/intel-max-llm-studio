# How the Intel Max 1100 performs and behaves

Status: 2027-01-01. Measured on one card. Nobody has repeated these results on another one yet.

This page is for developers who write or tune GPU code for Intel Data Center GPU Max (Ponte Vecchio) cards. It covers only the card: what it can
do, what slows it down and what surprised us. How this was used to speed up language models is in the
[guide](intel-max-1100-llm-guide.md).

## In short

- Reading memory levels off at about **700 GB/s**, not the rated 1,229.
- The card only gets there with **thousands of threads** and **large multiplies**. Small ones reach a third of it.
- Most slow kernels were **waiting for memory**, not calculating. Halving the instructions of one made it slower.
- Every kernel launch costs **about 2 to 4 microseconds**, often more than the work in it.
- A kernel that needs slightly **more threads than the card has** can take almost twice as long.
- Changing between kernels with 128 and 256 registers costs **2.9 microseconds** each time.
- A kernel that wins in a separate test **can lose in a real program**.

## Measured limits

| | Measured | Notes |
|---|---|---|
| Hardware threads | 3,584 | With 128 registers each. With 256 registers, half as many |
| Memory, reading | about 700 GB/s | Rated 1,229. Every sum was checked |
| Memory, copy and add | 826 GB/s | |
| Wait for one read from memory | 550 to 580 ns | Reads that depend on each other, spread over 1 GB |
| Launching a tiny kernel | 2.4 to 4.2 us | See Threads and launches |
| Changing the register count between kernels | 2.9 us | See Registers |
| Single precision | 21.9 TFLOPS | Intel's `xpu-smi` test |
| Slot (PCIe) | 19 GB/s | In a Gen 4 x16 slot. The same test |
| Clock | 1,550 MHz | 1,350 to 1,400 in the power test, at 289 W |

Test system: Max 1100 with 48 GB, Ubuntu 24.04, kernel 6.8, `intel-i915-dkms` 1.25.2.57, compute runtime 25.18.33578, oneAPI 2026.1.

## Memory

**It takes many threads to use the memory.** With one 256-byte read per thread:

| Threads | Speed |
|---|---|
| 448 | 186 GB/s |
| 1,792 | 674 GB/s |
| more | about 700 GB/s |

More reads per thread did not help further. The numbers fit the wait for one read, which Chips and Cheese
[also measured](https://chipsandcheese.com/p/intels-ponte-vecchio-chiplets-gone-crazy). We do not know why the rest of the rated speed is out of reach.

**Small multiplies never get near it.** One vector times an 8-bit matrix, with the same kernel repeated over copies in memory:

| Matrix | Size | Time | Speed |
|---|---|---|---|
| 2,048 x 2,048 | 4.5 MB | 20.5 us | 217 GB/s |
| 2,304 x 3,072 | 7.5 MB | 35.2 us | 214 GB/s |
| 4,096 x 2,048 | 8.9 MB | 24.5 us | 363 GB/s |
| 2,048 x 8,192 | 17.8 MB | 31.1 us | 574 GB/s |
| 2,048 x 12,288 | 26.7 MB | 42.2 us | 633 GB/s |
| 4,096 x 12,288 | 53.5 MB | 77.4 us | 691 GB/s |

From 18 MB up, the exact kernel hardly mattered. Twenty other ways to split the work among threads were at best 2% faster and at worst 18% slower.

To find kernels worth fixing, divide the bytes a kernel reads by its time and compare with this table.

## Waiting costs more than calculating

- **Read a lot at once.** A kernel with one thread per row read its row in 32 small steps and waited each time. Four threads per row with 1 KB reads
  took a 2,048 x 128 16-bit matrix from 27.1 to 4.3 us.
- **Ask for everything before the first sum.** In a 2-bit multiply this helped, together with preparing the input only once: 58.5 to 45.8 us.
- **Fewer instructions are not enough.** For the same multiply we first used the packed dot product (`dp4a`). It needed about half the instructions and
  was up to twice as slow. Each thread waited for one row before it asked for the next, and prepared the input again.
- **Use block loads.** The 2D block loads need rows of at least 64 bytes. Fetching a 256 x 8,192 8-bit matrix with them instead of row by row
  took a multiply by 512 vectors from 940 to 131 us.

## Threads and launches

**Stay within one round of threads.** A kernel with 4,096 threads on this 3,584-thread card needed a second round for the last 512. With twice the
work per thread it used 2,048 threads, and went from 863 to 469 us.

**Too few threads are as bad.** A packing kernel with 256 values per thread left much of the card idle. With 32 values per thread and 128 registers, the
whole step went from 737 to 537 us.

**But more than one round can win.** A matrix multiply of 32 blocks of 2,304 x 2,304 8-bit weights, a different one for each of a few vectors, was fastest
with 8 rows per thread, about 9,200 threads or two and a half rounds: 320 us. With 32 rows and 256 registers, 2,304 threads, it took 337 us, and with 32
rows and 128 registers 471 us. So measure the share of a thread and the registers together.

**A launch is never free.** Each thread in this kernel reads and writes 64 bytes and does nothing else:

| Threads | Time per launch |
|---|---|
| 64 | 2.4 us |
| 1,024 | 3.3 us |
| 1,792 | 4.2 us |
| 7,168 | 3.5 us |

We do not know why 7,168 threads took less time than 1,792. Two different kernels in turn took the same time as one kernel repeated.

**Join small steps.** Four dependent steps over 2,048 values took 14.2 us as four launches and 2.9 us as one.

## Registers

A kernel can use 128 registers per thread, or 256 with half as many threads
([Intel's description](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/small-register-mode-vs-large-register-mode.html)).
Neither is always better:

- A kernel that reads much from memory went from about 21 to 10 us with 256, most likely because fewer threads compete for the memory.
- Small 32-bit products got slower with 256.

**Check that you really get 256.** When we built ESIMD kernels ahead of time (`-fsycl-targets=spir64_gen`, `-device pvc`, oneAPI 2026.1), the property
`grf_size<256>` was ignored without a warning. Most of our kernels that asked for 256 got 128. To check, build with `IGC_ShaderDumpEnable=1` and `IGC_DumpToCustomDir` set, and
look for `grf_count` in the `.zeinfo` files.

**Changing between the two costs 2.9 us.** Every time a kernel uses another register count than the one before it, the card needs 2.9 us more. So one
kernel with 256 registers between kernels with 128 costs 5.8 us extra, often more than its own work. We found no figure from Intel.

| 64 threads, nothing but the launch | Time per kernel |
|---|---|
| All with 128 registers, or all with 256 | 2.4 us |
| Four with 128, then four with 256 | 3.1 us |
| Two and two | 3.9 us |
| In turn | 5.3 us |

The cost per change was 2.89 to 2.93 us in all eight combinations of 64 to 7,168 threads and zero or four reads from memory. So keep kernels with 256
registers together, or use 128 for short kernels. In long kernels the cost hardly matters, and
256 can be faster: with a tiny kernel after each, a 2,048 x 256 multiply of four tokens took 13.1 us with 256 and 7.0 us with 128, but a feed-forward of 2 x 50
million 4-bit weights and five tokens took 95.7 us with 256 and 107.1 us with 128.

## Starting an ESIMD kernel can cost more than it saves

Turning a table of 16-bit numbers round (rows to columns), one value at a time in plain SYCL against tiles of 16 x 32 in ESIMD, each launched repeatedly:

| Table | Plain SYCL | ESIMD tiles |
|---|---|---|
| 0.06 MB | **4 us** | 14 us |
| 0.26 MB | **8 us** | 14 us |
| 0.72 MB | 10 to 14 us | 15 us |
| 1.05 MB | 18 us | 16 us |
| 3.15 MB | 43 to 50 us | **20 us** |

Even the smallest table took the ESIMD kernel about 12 us. We do not know why. We use it from about 1 MB.

## 64-bit division is very slow

The card has no hardware for 64-bit integer division. It is easy to cause by accident in SYCL, because `get_group()` and `get_global_id()` return 64-bit
numbers:

```cpp
const int e = it.get_group(0) / groups;   // 64-bit division, even though groups and e are int

const int n = it.get_group(0);            // 32-bit from here on
const int e = n / groups;
```

This change alone took one kernel from 43 to 23 us. Dividing by a constant power of two is fine.

## A separate test can mislead

Two 8-bit multiply kernels won clearly in a separate test that repeats one kernel, and gained nothing in a real program:

| Matrix | Separate test, old and new | Real program, old and new |
|---|---|---|
| 2,048 x 2,048 | 20.5 and 13.4 us | about 11.5 and 16.5 us |
| 4,096 x 2,048 | 32 and 19 us | No change in total time |

The times in the real program leave out about 3.9 us that the timer adds.

In the first case there are two reasons. The separate test repeated one kernel, which the old kernel dislikes. And the new kernel uses 256 registers while its
neighbours use 128, so the program pays for two changes each time. The same multiply with a tiny kernel after each one shows both:

| 2,048 x 2,048, separate test | Repeated | Tiny kernels with 128 registers in between | Tiny kernels with 256 in between |
|---|---|---|---|
| Old kernel, 128 registers | 17.7 us | 10.9 us | 16.7 us |
| New kernel, 256 registers | 18.6 us | 18.6 us | 13.9 us |

The time of the tiny kernel is taken off. These times come from a later run, in which the new kernel really had 256 registers. In the first test it had 128, by
the mistake described under Registers. Why the old kernel dislikes being repeated is not known. The speeds of small multiplies in the table under Memory are for
repeated kernels too, so a real program can be faster.

So put other work between the kernels you compare, and use separate tests to find ideas. Decide with both kernels in the real program, switched on and off in the same run.

## Behavior to know about

- **Short slowdowns.** When work starts, the card can report `prochot` and drop from 1,550 to about 1,400 MHz for 0.1 to 0.3 seconds, even below 50 C.
  The likely reason is the limit on short power peaks. While writing replies it cost almost no speed.
- **Dense matrix work lowers the clock.** With large 8-bit by 16-bit matrix multiplies one after another, the card slowed down up to 20 times in
  5 seconds, to between 1,150 and 1,300 MHz, and gave `prochot` and sometimes `pl4` (the limit on short power peaks) as the reason. The average was
  235 to 273 W, below the 300 W limit. Everything else running between those multiplies took about 30% longer too. So a kernel can look slower
  only because of what ran before it, and a faster multiply gains less in a program than in a short test.
- **Asking for too much memory can hang the driver** for minutes instead of failing. Keep some free. We leave 4 GB.
- **Shared local memory is rounded up.** A kernel that reserves too little can still work at most sizes and give wrong results at a few. One of ours failed
  only for rows of 481-496 and 961-1,008 values, so test many sizes.
- **The first run is slow.** The driver compiles kernels when they are first needed, which can take a minute or more for a large program. It keeps them in
  `~/.cache/neo_compiler_cache`.
- **`device_memory_health` always says OK** in driver 1.25.2.57. The counters in `gt/gt0/error_counter` under `/sys/class/drm/card*` are the ones to read.
- **Two unexplained crashes.** Twice our computer went down while the card was in use and left the same fatal PCIe record: a memory write from the card,
  marked as bad data. We do not know the cause, or whether other machines are affected.

## How this was measured

- The separate multiply tests check their results against the processor. For the table of 8-bit multiplies, copies of each matrix fill at least 1.2 GB, so
  they do not come from the cache.
- Those times are medians of nine runs, with the kernels taking turns.
- Errors, clock and power are logged during each test. See [card-log.py](../server/tests/card-log.py).
