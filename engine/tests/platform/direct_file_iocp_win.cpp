// Windows IOCP DirectFile regression test:
// 1) wait() must never write past `out[max]` (and must not lose overflowed completions) when
//    lpOverlapped == nullptr packets drain `immediate` + WAKE_TAG in the same batch as overlapped completions.
// 2) close() / ~DirectFile() must CancelIoEx and drain all in-flight overlapped reads before closing handles
//    and freeing Req* / OVERLAPPED structures (even when another handle keeps the kernel file object open).
#include "strata/platform/direct_file.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using strata::platform::Completion;
using strata::platform::DirectFile;

static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static HANDLE dup_matching_file_handle(const std::wstring& target_substr) {
    // ProcessHandleInformation (51, Win8+) enumerates only live handles of this process so we never probe invalid handles.
    struct HandleEntry {
        HANDLE HandleValue;
        ULONG_PTR HandleCount;
        ULONG_PTR PointerCount;
        ULONG GrantedAccess;
        ULONG ObjectTypeIndex;
        ULONG HandleAttributes;
        ULONG Reserved;
    };
    struct HandleSnapshot {
        ULONG_PTR NumberOfHandles;
        ULONG_PTR Reserved;
        HandleEntry Handles[1];
    };
    using NtQueryInfoProcFn = LONG (NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) return INVALID_HANDLE_VALUE;
    auto nt_query = reinterpret_cast<NtQueryInfoProcFn>(GetProcAddress(ntdll, "NtQueryInformationProcess"));
    if (!nt_query) return INVALID_HANDLE_VALUE;

    constexpr ULONG kProcessHandleInformation = 51;
    constexpr LONG kStatusInfoLengthMismatch = static_cast<LONG>(0xC0000004L);
    ULONG buf_bytes = 64 * 1024;
    std::vector<uint8_t> raw;
    for (int attempt = 0; attempt < 6; ++attempt) {
        raw.resize(buf_bytes);
        ULONG ret_len = 0;
        const LONG st = nt_query(GetCurrentProcess(), kProcessHandleInformation, raw.data(), buf_bytes, &ret_len);
        if (st >= 0) break;
        if (st != kStatusInfoLengthMismatch) return INVALID_HANDLE_VALUE;
        buf_bytes = ret_len > buf_bytes ? ret_len + 4096 : buf_bytes * 2;
    }
    const auto* snap = reinterpret_cast<const HandleSnapshot*>(raw.data());
    wchar_t name_buf[1024];
    for (ULONG_PTR i = 0; i < snap->NumberOfHandles; ++i) {
        HANDLE h = snap->Handles[i].HandleValue;
        if (GetFileType(h) != FILE_TYPE_DISK) continue;
        const DWORD len = GetFinalPathNameByHandleW(h, name_buf, 1024, FILE_NAME_NORMALIZED);
        if (len > 0 && len < 1024) {
            const std::wstring p(name_buf, len);
            if (p.find(target_substr) != std::wstring::npos) {
                HANDLE dup = INVALID_HANDLE_VALUE;
                if (DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                    return dup;
                }
            }
        }
    }
    return INVALID_HANDLE_VALUE;
}

static void test_wait_bounds_and_no_loss(const std::string& path, uint32_t& out_align) {
    DirectFile df;
    std::string err;
    check(df.open(path, err), ("open: " + err).c_str());
    const uint32_t align = df.sector_alignment();
    out_align = align;
    check(align >= DirectFile::alignment() && (align & (align - 1)) == 0, "invalid sector_alignment");

    // max <= 0 must return 0 without touching out, even when a completion packet is already queued.
    df.wake();
    Sleep(5);
    check(df.wait(nullptr, 0, 0) == 0, "wait(max=0) did not return 0");
    check(df.wait(nullptr, -1, 0) == 0, "wait(max=-1) did not return 0");
    Completion wake_c{};
    check(df.wait(&wake_c, 1, 5000) == 1 && wake_c.tag == DirectFile::WAKE_TAG, "queued wake lost after max<=0 calls");

    void* rw_buf = DirectFile::alloc_aligned((size_t) align * 4);
    void* ro_buf = VirtualAlloc(nullptr, align, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
    check(rw_buf != nullptr && ro_buf != nullptr, "buffer allocation");

    constexpr uint64_t BATCHES = 400;
    constexpr uint64_t PER_BATCH = 6;
    constexpr uint64_t TOTAL = BATCHES * PER_BATCH;
    std::vector<uint8_t> seen((size_t) TOTAL, 0);
    std::atomic<int> inflight{0};
    std::atomic<bool> submit_ok{true};
    std::atomic<bool> stop_submit{false};

    std::thread submitter([&] {
        std::string e;
        uint64_t tag = 0;
        for (uint64_t b = 0; b < BATCHES && !stop_submit.load(std::memory_order_relaxed); ++b) {
            while (inflight.load(std::memory_order_relaxed) > 24 && !stop_submit.load(std::memory_order_relaxed)) {
                std::this_thread::yield();
            }
            if (stop_submit.load(std::memory_order_relaxed)) return;
            // Mix sync-failing reads (ro_buf -> immediate queue + nullptr nudge) and valid reads (IOCP).
            bool ok = true;
            ok &= df.submit(0,                     ro_buf,                        align, tag++, e);
            ok &= df.submit(0,                     ro_buf,                        align, tag++, e);
            ok &= df.submit(0,                     (char*) rw_buf + 0,            align, tag++, e);
            ok &= df.submit((uint64_t) align * 1,  (char*) rw_buf + align * 1,    align, tag++, e);
            ok &= df.submit((uint64_t) align * 2,  (char*) rw_buf + align * 2,    align, tag++, e);
            ok &= df.submit((uint64_t) align * 3,  (char*) rw_buf + align * 3,    align, tag++, e);
            if (!ok) { submit_ok.store(false); return; }
            inflight.fetch_add((int) PER_BATCH, std::memory_order_relaxed);
        }
    });

    constexpr int MAX_OUT = 4;
    constexpr int CANARY_SLOTS = 16;
    constexpr uint64_t CANARY_TAG = 0xDEADBEEFCAFEBABEull;
    struct GuardedBuf {
        Completion out[MAX_OUT];
        Completion canary[CANARY_SLOTS];
    };

    try {
        uint64_t received = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (received < TOTAL) {
            check(std::chrono::steady_clock::now() < deadline, "wait timed out before all completions arrived");
            GuardedBuf gb;
            for (int i = 0; i < CANARY_SLOTS; ++i) gb.canary[i] = Completion{CANARY_TAG, 0x12345678u, false};
            const int n = df.wait(gb.out, MAX_OUT, 50);
            for (int i = 0; i < CANARY_SLOTS; ++i) {
                check(gb.canary[i].tag == CANARY_TAG && gb.canary[i].bytes == 0x12345678u && !gb.canary[i].ok,
                      "wait() overwrote past out[max]");
            }
            check(n >= 0 && n <= MAX_OUT, "wait() returned out-of-range count");
            int real_done = 0;
            for (int i = 0; i < n; ++i) {
                if (gb.out[i].tag == DirectFile::WAKE_TAG) continue;
                check(gb.out[i].tag < TOTAL, "unexpected completion tag");
                check(seen[(size_t) gb.out[i].tag] == 0, "duplicate completion tag");
                seen[(size_t) gb.out[i].tag] = 1;
                ++received;
                ++real_done;
            }
            inflight.fetch_sub(real_done, std::memory_order_relaxed);
        }
    } catch (...) {
        stop_submit.store(true, std::memory_order_relaxed);
        if (submitter.joinable()) submitter.join();
        df.close();
        VirtualFree(ro_buf, 0, MEM_RELEASE);
        DirectFile::free_aligned(rw_buf);
        throw;
    }

    if (submitter.joinable()) submitter.join();
    check(submit_ok.load(), "submit failed");
    df.close();
    VirtualFree(ro_buf, 0, MEM_RELEASE);
    DirectFile::free_aligned(rw_buf);
}

static void test_close_cancels_and_drains(const std::string& path, const std::wstring& wfname, uint32_t align) {
    constexpr size_t CHUNK = 512 * 1024;  // 512 KiB
    constexpr int N = 64;                 // 32 MiB
    void* buf = DirectFile::alloc_aligned(CHUNK * N);
    check(buf != nullptr, "drain buffer allocation");
    std::memset(buf, 0, CHUNK * N);

    HANDLE dup = INVALID_HANDLE_VALUE;
    int done_at_dtor = 0;
    try {
        auto df = std::make_unique<DirectFile>();
        std::string err;
        check(df->open(path, err), ("open drain file: " + err).c_str());
        dup = dup_matching_file_handle(wfname);
        check(dup != INVALID_HANDLE_VALUE, "failed to duplicate DirectFile handle");

        for (int i = 0; i < N; ++i) {
            check(df->submit((uint64_t) i * CHUNK, (char*) buf + (size_t) i * CHUNK, (uint32_t) CHUNK, (uint64_t) i, err),
                  ("submit drain: " + err).c_str());
        }
        Sleep(2);
        df.reset();  // Must CancelIoEx + drain all in-flight I/O before deleting Req*/OVERLAPPED and returning.

        for (int i = 0; i < N; ++i) {
            if (((volatile unsigned char*) buf)[(size_t) i * CHUNK + CHUNK - 1] == 'M') ++done_at_dtor;
        }
        Sleep(200);
        int done_after = 0;
        for (int i = 0; i < N; ++i) {
            if (((volatile unsigned char*) buf)[(size_t) i * CHUNK + CHUNK - 1] == 'M') ++done_after;
        }
        check(done_after == done_at_dtor, "kernel wrote into read buffer after ~DirectFile() returned");

        // Reopen reuse check: close() with un-drained reads must leave no stale completions on reopen.
        DirectFile f2;
        check(f2.open(path, err), ("reopen1: " + err).c_str());
        check(f2.submit(0, buf, align, 77, err), err.c_str());
        f2.close();
        check(f2.open(path, err), ("reopen2: " + err).c_str());
        Completion c;
        check(f2.wait(&c, 1, 0) == 0, "stale completion after close+reopen");
        check(f2.submit(0, buf, align, 88, err), err.c_str());
        check(f2.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 88 && c.bytes == align, "reopened read failed");
        f2.close();
    } catch (...) {
        if (dup != INVALID_HANDLE_VALUE) CloseHandle(dup);
        DirectFile::free_aligned(buf);
        throw;
    }
    if (dup != INVALID_HANDLE_VALUE) CloseHandle(dup);
    DirectFile::free_aligned(buf);
}

int main() {
    char temp_dir[MAX_PATH];
    const DWORD tn = GetTempPathA(MAX_PATH, temp_dir);
    check(tn > 0 && tn < MAX_PATH, "GetTempPathA");
    const std::string pid = std::to_string(GetCurrentProcessId());
    const std::string fname_small = "strata-iocp-small-" + pid + ".bin";
    const std::string fname_large = "strata-iocp-large-" + pid + ".bin";
    const std::string path_small = std::string(temp_dir) + fname_small;
    const std::string path_large = std::string(temp_dir) + fname_large;

    int rc = 0;
    try {
        {
            std::ofstream ofs(path_small, std::ios::binary | std::ios::trunc);
            std::vector<char> data(64 * 1024 * 4, 'A');  // >= 4 * sector_alignment() even on 64 KiB volumes
            ofs.write(data.data(), (std::streamsize) data.size());
        }
        {
            HANDLE hf = CreateFileA(path_large.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            check(hf != INVALID_HANDLE_VALUE, "create large temp file");
            std::vector<char> chunk(512 * 1024, 'M');
            DWORD w = 0;
            for (int i = 0; i < 64; ++i) check(WriteFile(hf, chunk.data(), (DWORD) chunk.size(), &w, nullptr) && w == chunk.size(), "write large temp file");
            FlushFileBuffers(hf);
            CloseHandle(hf);
        }

        uint32_t align = DirectFile::alignment();
        test_wait_bounds_and_no_loss(path_small, align);
        test_close_cancels_and_drains(path_large, std::wstring(fname_large.begin(), fname_large.end()), align);
        std::cout << "direct_file_iocp_win: passed wait bounds/no-loss, close cancel+drain, reopen\n";
    } catch (const std::exception& e) {
        std::cerr << "direct_file_iocp_win: FAILED: " << e.what() << '\n';
        rc = 1;
    }
    DeleteFileA(path_small.c_str());
    DeleteFileA(path_large.c_str());
    return rc;
}
