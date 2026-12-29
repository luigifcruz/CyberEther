#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#if defined(__linux__)
#include <fstream>
#endif
#include <future>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "jetstream/config.hh"
#include "jetstream/platform.hh"

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)
#include <httplib.h>
#ifdef ERROR
#undef ERROR
#endif
#ifdef FATAL
#undef FATAL
#endif
#endif

#if defined(JST_OS_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#undef ERROR
#undef FATAL
#else
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

using namespace Jetstream;

namespace {

#if defined(JST_OS_WINDOWS)
using SocketHandle = SOCKET;
using SocketLength = int;
constexpr SocketHandle InvalidSocket = INVALID_SOCKET;
#else
using SocketHandle = int;
using SocketLength = socklen_t;
constexpr SocketHandle InvalidSocket = -1;
#endif

constexpr bool kWebSocketClientSupported =
#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)
    true;
#else
    false;
#endif

constexpr U16 kMulticastPort = 5000;
constexpr I32 kListenBacklog = 8;
constexpr U64 kControlBufferBytes = 64;
constexpr U64 kOversizedDatagramBytes = 65536;
constexpr U64 kTcpTimeoutMilliseconds = 1000;
constexpr U64 kMillisecondsPerSecond = 1000;
constexpr U64 kMicrosecondsPerMillisecond = 1000;
constexpr U64 kNoConnectionWaitMilliseconds = 100;
constexpr U64 kWebSocketConnectTimeoutSeconds = 5;
constexpr U64 kWebSocketUnboundedReadSeconds = 0;
constexpr U64 kWebSocketShortTimeoutSeconds = 1;
constexpr I32 kHttpSwitchingProtocolsStatus = 101;
constexpr I32 kHttpForbiddenStatus = 403;
constexpr U64 kHttpReadBufferBytes = 4096;
constexpr U64 kReuseStreamCount = 4;
constexpr auto kBoundedCompletionWait = std::chrono::seconds(2);
constexpr auto kServerWatchdogWait = std::chrono::seconds(10);
constexpr auto kServerReadPollTimeout = std::chrono::milliseconds(20);
constexpr auto kReadBlockSettleDelay = std::chrono::milliseconds(20);
constexpr auto kZeroWait = std::chrono::milliseconds(0);

void CloseNativeSocket(const SocketHandle handle) {
    if (handle == InvalidSocket) {
        return;
    }
#if defined(JST_OS_WINDOWS)
    closesocket(handle);
#else
    ::close(handle);
#endif
}

struct WinsockGuard {
#if defined(JST_OS_WINDOWS)
    bool started = false;

    WinsockGuard() {
        WSADATA data;
        started = WSAStartup(MAKEWORD(2, 2), &data) == 0;
        REQUIRE(started);
    }

    ~WinsockGuard() {
        if (started) {
            WSACleanup();
        }
    }
#else
    WinsockGuard() = default;
    ~WinsockGuard() = default;
#endif

    WinsockGuard(const WinsockGuard&) = delete;
    WinsockGuard& operator=(const WinsockGuard&) = delete;
};

struct NativeSocket {
    WinsockGuard winsock;
    SocketHandle handle;

    explicit NativeSocket(const int family) : handle(::socket(family, SOCK_DGRAM, IPPROTO_UDP)) {
        REQUIRE(handle != InvalidSocket);
    }

    ~NativeSocket() {
        CloseNativeSocket(handle);
    }

    NativeSocket(const NativeSocket&) = delete;
    NativeSocket& operator=(const NativeSocket&) = delete;
};

struct NativeTcpSocket {
    SocketHandle handle = InvalidSocket;

    NativeTcpSocket() = default;
    explicit NativeTcpSocket(const SocketHandle socketHandle) : handle(socketHandle) {}

    NativeTcpSocket(NativeTcpSocket&& other) noexcept : handle(other.handle) {
        other.handle = InvalidSocket;
    }

    NativeTcpSocket& operator=(NativeTcpSocket&& other) noexcept {
        if (this != &other) {
            CloseNativeSocket(handle);
            handle = other.handle;
            other.handle = InvalidSocket;
        }
        return *this;
    }

    ~NativeTcpSocket() {
        CloseNativeSocket(handle);
    }

    NativeTcpSocket(const NativeTcpSocket&) = delete;
    NativeTcpSocket& operator=(const NativeTcpSocket&) = delete;

    bool valid() const {
        return handle != InvalidSocket;
    }

    void close() {
        CloseNativeSocket(handle);
        handle = InvalidSocket;
    }

    bool sendAll(const std::string_view data) const {
#if defined(MSG_NOSIGNAL)
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        U64 sent = 0;
        while (sent < data.size()) {
#if defined(JST_OS_WINDOWS)
            const int written = ::send(handle, data.data() + sent, static_cast<int>(data.size() - sent), flags);
#else
            const ssize_t written = ::send(handle, data.data() + sent, data.size() - sent, flags);
#endif
            if (written <= 0) {
                return false;
            }
            sent += static_cast<U64>(written);
        }
        return true;
    }

    std::string readHttpRequest() const {
        std::string request;
        std::array<char, kHttpReadBufferBytes> buffer{};
        while (request.find("\r\n\r\n") == std::string::npos) {
#if defined(JST_OS_WINDOWS)
            const int received = ::recv(handle, buffer.data(), static_cast<int>(buffer.size()), 0);
#else
            const ssize_t received = ::recv(handle, buffer.data(), buffer.size(), 0);
#endif
            if (received <= 0) {
                break;
            }
            request.append(buffer.data(), static_cast<U64>(received));
        }
        return request;
    }
};

struct NativeTcpListener {
    WinsockGuard winsock;
    NativeTcpSocket socket;
    U16 port = 0;

    NativeTcpListener() : socket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) {
        REQUIRE(socket.valid());
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        SocketLength length = sizeof(address);
        REQUIRE(::bind(socket.handle, reinterpret_cast<const sockaddr*>(&address), length) == 0);
        REQUIRE(::listen(socket.handle, kListenBacklog) == 0);
        REQUIRE(getsockname(socket.handle, reinterpret_cast<sockaddr*>(&address), &length) == 0);
        port = ntohs(address.sin_port);
        REQUIRE(port != 0);
    }

    Result accept(NativeTcpSocket& accepted, const U64 timeoutMilliseconds) const {
        accepted.close();
#if defined(JST_OS_WINDOWS)
        fd_set readable;
        FD_ZERO(&readable);
        FD_SET(socket.handle, &readable);
        timeval wait{};
        wait.tv_sec = static_cast<long>(timeoutMilliseconds / kMillisecondsPerSecond);
        wait.tv_usec = static_cast<long>((timeoutMilliseconds % kMillisecondsPerSecond) * kMicrosecondsPerMillisecond);
        const int ready = ::select(0, &readable, nullptr, nullptr, &wait);
#else
        pollfd entry{};
        entry.fd = socket.handle;
        entry.events = POLLIN;
        int ready = 0;
        do {
            ready = ::poll(&entry, 1, static_cast<int>(timeoutMilliseconds));
        } while (ready < 0 && errno == EINTR);
#endif
        if (ready == 0) {
            return Result::TIMEOUT;
        }
        if (ready < 0) {
            return Result::ERROR;
        }

        const SocketHandle peerHandle = ::accept(socket.handle, nullptr, nullptr);
        if (peerHandle == InvalidSocket) {
            return Result::ERROR;
        }
#if defined(JST_OS_WINDOWS)
        const DWORD timeout = static_cast<DWORD>(kTcpTimeoutMilliseconds);
#else
        const timeval timeout{static_cast<time_t>(kTcpTimeoutMilliseconds / kMillisecondsPerSecond), 0};
#endif
        if (setsockopt(peerHandle,
                       SOL_SOCKET,
                       SO_RCVTIMEO,
                       reinterpret_cast<const char*>(&timeout),
                       sizeof(timeout)) != 0) {
            CloseNativeSocket(peerHandle);
            return Result::ERROR;
        }
        accepted = NativeTcpSocket(peerHandle);

        return Result::SUCCESS;
    }
};

struct ReleaseSignal {
    std::promise<void> promise;
    std::shared_future<void> future = promise.get_future().share();
    std::atomic<bool> released{false};

    void release() {
        if (!released.exchange(true)) {
            promise.set_value();
        }
    }
};

struct ScopedThread {
    std::thread thread;
    ReleaseSignal* signal = nullptr;

    ScopedThread() = default;

    ScopedThread(std::thread worker, ReleaseSignal* releaseSignal = nullptr)
        : thread(std::move(worker)), signal(releaseSignal) {}

    ~ScopedThread() {
        join();
    }

    ScopedThread(const ScopedThread&) = delete;
    ScopedThread& operator=(const ScopedThread&) = delete;

    void join() {
        if (signal) {
            signal->release();
        }
        if (thread.joinable()) {
            thread.join();
        }
    }
};

struct ScopedRelease {
    ReleaseSignal& signal;

    explicit ScopedRelease(ReleaseSignal& releaseSignal) : signal(releaseSignal) {}

    ~ScopedRelease() {
        signal.release();
    }

    ScopedRelease(const ScopedRelease&) = delete;
    ScopedRelease& operator=(const ScopedRelease&) = delete;
};

bool PeerIdleWithoutEof(const NativeTcpSocket& peer) {
#if defined(JST_OS_WINDOWS)
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(peer.handle, &readable);
    timeval immediate{};
    return ::select(0, &readable, nullptr, nullptr, &immediate) == 0;
#else
    pollfd entry{};
    entry.fd = peer.handle;
    entry.events = POLLIN;
    int ready = 0;
    do {
        ready = ::poll(&entry, 1, 0);
    } while (ready < 0 && errno == EINTR);
    return ready == 0;
#endif
}

void VerifyTcpBidirectionalAlive(const NativeTcpSocket& peer, Platform::TcpSocket& client) {
    REQUIRE(client.alive());
    REQUIRE(PeerIdleWithoutEof(peer));

    const char serverToClient = 'r';
    REQUIRE(peer.sendAll(std::string_view(&serverToClient, 1)));
    char receivedByClient = 0;
    U64 receivedBytes = 0;
    REQUIRE(client.receive(&receivedByClient, 1, receivedBytes) == Result::SUCCESS);
    REQUIRE(receivedBytes == 1);
    REQUIRE(receivedByClient == serverToClient);

    const char clientToServer = 's';
    REQUIRE(client.send(&clientToServer, 1) == Result::SUCCESS);
    char receivedByPeer = 0;
    REQUIRE(::recv(peer.handle, &receivedByPeer, 1, 0) == 1);
    REQUIRE(receivedByPeer == clientToServer);
}

void VerifyReusePoolIntact(NativeTcpListener& unrelatedListener, Platform::WebSocket::Client& target) {
    std::array<Platform::TcpSocket, kReuseStreamCount> unrelatedClients;
    std::array<NativeTcpSocket, kReuseStreamCount> unrelatedPeers;
    std::string error;
    for (U64 index = 0; index < kReuseStreamCount; ++index) {
        REQUIRE(unrelatedClients[index].connect({
            .address = "127.0.0.1",
            .port = unrelatedListener.port,
            .connectTimeoutMilliseconds = kTcpTimeoutMilliseconds,
            .readTimeoutMilliseconds = kTcpTimeoutMilliseconds,
            .writeTimeoutMilliseconds = kTcpTimeoutMilliseconds,
        }, error) == Result::SUCCESS);
        REQUIRE(unrelatedListener.accept(unrelatedPeers[index], kTcpTimeoutMilliseconds) == Result::SUCCESS);
    }

    target.interrupt();
    for (U64 index = 0; index < kReuseStreamCount; ++index) {
        VerifyTcpBidirectionalAlive(unrelatedPeers[index], unrelatedClients[index]);
    }
}

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)
struct LocalWebSocketServer {
    httplib::Server server;
    std::thread thread;
    U16 port = 0;

    template<typename Handler>
    explicit LocalWebSocketServer(Handler&& handler) {
        server.WebSocket("/link", std::forward<Handler>(handler));
        const int boundPort = server.bind_to_any_port("127.0.0.1");
        REQUIRE(boundPort > 0);
        port = static_cast<U16>(boundPort);
        thread = std::thread([this]() {
            server.listen_after_bind();
        });
        server.wait_until_ready();
    }

    ~LocalWebSocketServer() {
        stop();
    }

    LocalWebSocketServer(const LocalWebSocketServer&) = delete;
    LocalWebSocketServer& operator=(const LocalWebSocketServer&) = delete;

    void stop() {
        server.stop();
        if (thread.joinable()) {
            thread.join();
        }
    }
};

void VerifyClosedWebSocketReuse(NativeTcpListener& unrelatedListener) {
    std::atomic<bool> serverObservedClose{false};
    LocalWebSocketServer server([&](const httplib::Request&, httplib::ws::WebSocket& socket) {
        socket.set_read_timeout(kServerReadPollTimeout);
        std::string frame;
        while (socket.is_open()) {
            const auto readState = socket.read(frame);
            if (readState == httplib::ws::Timeout) {
                continue;
            }
            if (readState == httplib::ws::Fail) {
                serverObservedClose = true;
                break;
            }
        }
    });

    Platform::WebSocket::Client connected({
        .url = "ws://127.0.0.1:" + std::to_string(server.port) + "/link",
        .connectTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        .readTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
    });
    REQUIRE(connected.valid());

    const auto upgradeConnection = connected.connect();
    REQUIRE(upgradeConnection);
    REQUIRE(upgradeConnection.status == kHttpSwitchingProtocolsStatus);
    REQUIRE(connected.open());

    connected.close();
    server.stop();
    REQUIRE(serverObservedClose.load());

    REQUIRE_FALSE(connected.connect());

    VerifyReusePoolIntact(unrelatedListener, connected);
}

void VerifyBlockedWebSocketReadInterrupt() {
    ReleaseSignal releaseServer;
    std::atomic<bool> serverReleasedExplicitly{false};
    LocalWebSocketServer server([&](const httplib::Request&, httplib::ws::WebSocket& socket) {
        socket.send("ready");
        serverReleasedExplicitly = releaseServer.future.wait_for(kServerWatchdogWait) == std::future_status::ready;
    });
    ScopedRelease releaseOnExit(releaseServer);

    Platform::WebSocket::Client reader({
        .url = "ws://127.0.0.1:" + std::to_string(server.port) + "/link",
        .connectTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        .readTimeoutSeconds = kWebSocketUnboundedReadSeconds,
        .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
    });
    REQUIRE(reader.valid());

    const auto connection = reader.connect();
    REQUIRE(connection);
    REQUIRE(connection.status == kHttpSwitchingProtocolsStatus);

    std::string readyPayload;
    REQUIRE(reader.read(readyPayload) == Platform::WebSocket::Message::Text);
    REQUIRE(readyPayload == "ready");

    std::promise<void> readStartedPromise;
    auto readStartedFuture = readStartedPromise.get_future();
    std::promise<Platform::WebSocket::Message> readResultPromise;
    auto readResultFuture = readResultPromise.get_future();
    std::string blockedPayload;
    ScopedThread readWorker(std::thread([&]() {
        readStartedPromise.set_value();
        readResultPromise.set_value(reader.read(blockedPayload));
    }));

    const auto startedWait = readStartedFuture.wait_for(kBoundedCompletionWait);
    std::future_status pendingBeforeInterrupt = std::future_status::ready;
    if (startedWait == std::future_status::ready) {
        std::this_thread::sleep_for(kReadBlockSettleDelay);
        pendingBeforeInterrupt = readResultFuture.wait_for(kZeroWait);
        reader.interrupt();
    }
    const auto readWait = readResultFuture.wait_for(kBoundedCompletionWait);
    const bool serverStillHolding = !serverReleasedExplicitly.load();
    releaseServer.release();
    readWorker.join();
    server.stop();

    REQUIRE(startedWait == std::future_status::ready);
    REQUIRE(pendingBeforeInterrupt == std::future_status::timeout);
    REQUIRE(readWait == std::future_status::ready);
    REQUIRE(serverStillHolding);
    REQUIRE(serverReleasedExplicitly.load());
    REQUIRE(readResultFuture.get() == Platform::WebSocket::Message::Closed);
}
#else
void VerifyClosedWebSocketReuse(NativeTcpListener&) {}
void VerifyBlockedWebSocketReadInterrupt() {}
#endif

struct UdpPeer {
    Platform::UdpSocket sender;
    NativeSocket receiver;
    Platform::UdpSocket::Config config;

    explicit UdpPeer(const int family) : receiver(family) {
        sockaddr_storage address{};
        SocketLength length;
        if (family == AF_INET) {
            auto& ipv4 = reinterpret_cast<sockaddr_in&>(address);
            ipv4.sin_family = AF_INET;
            ipv4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            length = sizeof(ipv4);
            config.address = "127.0.0.1";
        } else {
            auto& ipv6 = reinterpret_cast<sockaddr_in6&>(address);
            ipv6.sin6_family = AF_INET6;
            ipv6.sin6_addr = in6addr_loopback;
            length = sizeof(ipv6);
            config.address = "::1";
        }
        REQUIRE(::bind(receiver.handle, reinterpret_cast<const sockaddr*>(&address), length) == 0);
        REQUIRE(getsockname(receiver.handle, reinterpret_cast<sockaddr*>(&address), &length) == 0);
        config.port = family == AF_INET ? ntohs(reinterpret_cast<const sockaddr_in&>(address).sin_port)
                                       : ntohs(reinterpret_cast<const sockaddr_in6&>(address).sin6_port);
        config.timeoutMilliseconds = 100;
#if defined(JST_OS_WINDOWS)
        const DWORD timeout = 1000;
#else
        const timeval timeout{1, 0};
#endif
        REQUIRE(setsockopt(receiver.handle, SOL_SOCKET, SO_RCVTIMEO,
                          reinterpret_cast<const char*>(&timeout), sizeof(timeout)) == 0);
    }
};

}  // namespace

TEST_CASE("Single-hop UDP batches preserve datagrams on ephemeral ports", "[core][platform][udp]") {
    const auto address = GENERATE("127.0.0.1", "::1");
    constexpr U64 kPacketCount = 65;
    constexpr U64 kTimeoutMilliseconds = 500;
    Platform::UdpSocket receiver;
    Platform::UdpSocket sender;
    U16 port = 0;
    std::string local = "stale";
    REQUIRE(receiver.localPort(port, &local) == Result::ERROR);
    REQUIRE(port == 0);
    REQUIRE(local.empty());
    std::string error;
    REQUIRE(receiver.bind({.address = address, .timeoutMilliseconds = kTimeoutMilliseconds}, error) == Result::SUCCESS);
    REQUIRE(receiver.localPort(port) == Result::SUCCESS);
    REQUIRE(port != 0);
    REQUIRE(sender.connect({.address = address, .port = port, .singleHop = true}, error) == Result::SUCCESS);
    U16 source = 0;
    REQUIRE(sender.localPort(source) == Result::SUCCESS);
    REQUIRE(source != 0);

    std::array<std::array<U8, 2>, kPacketCount> data{};
    std::array<std::span<const U8>, kPacketCount> packets{};
    for (U64 index = 0; index < kPacketCount; ++index) {
        data[index][0] = static_cast<U8>(index);
        packets[index] = std::span(data[index]).first(1 + index % 2);
    }
    REQUIRE(receiver.sendBatch({}) == Result::ERROR);
    REQUIRE(receiver.sendBatch(packets) == Result::ERROR);
    REQUIRE(sender.sendBatch({}) == Result::SUCCESS);
    REQUIRE(sender.sendBatch(packets) == Result::SUCCESS);
    for (const auto packet : packets) {
        std::array<U8, 2> output{};
        U64 received = 0;
        REQUIRE(receiver.receive(output.data(), output.size(), received) == Result::SUCCESS);
        REQUIRE(received == packet.size());
        REQUIRE(std::equal(packet.begin(), packet.end(), output.begin()));
    }

    const std::array<U8, 2> firstValid = {'a', 'b'};
    const std::vector<U8> oversized(kOversizedDatagramBytes, 'x');
    const std::array<U8, 2> droppedTail = {'c', 'd'};
    const std::array<U8, 2> recoveryMarker = {'e', 'f'};
    const std::array<std::span<const U8>, 3> mixedBatch = {
        std::span<const U8>(firstValid),
        std::span<const U8>(oversized),
        std::span<const U8>(droppedTail),
    };
    REQUIRE(sender.sendBatch(mixedBatch) == Result::ERROR);
    REQUIRE(sender.open());

    std::array<U8, 2> drained{};
    U64 drainedBytes = 0;
    const Result drainResult = receiver.receive(drained.data(), drained.size(), drainedBytes);
    REQUIRE(drainResult == Result::SUCCESS);
    REQUIRE(drainedBytes == firstValid.size());
    REQUIRE(std::equal(firstValid.begin(), firstValid.end(), drained.begin()));

    const std::array<std::span<const U8>, 1> recoveryBatch = {std::span<const U8>(recoveryMarker)};
    REQUIRE(sender.sendBatch(recoveryBatch) == Result::SUCCESS);
    std::array<U8, 2> recovered{};
    U64 recoveredBytes = 0;
    REQUIRE(receiver.receive(recovered.data(), recovered.size(), recoveredBytes) == Result::SUCCESS);
    REQUIRE(recoveredBytes == recoveryMarker.size());
    REQUIRE(std::equal(recoveryMarker.begin(), recoveryMarker.end(), recovered.begin()));

    sender.close();
    REQUIRE(sender.sendBatch(packets) == Result::ERROR);
    REQUIRE(sender.localPort(source) == Result::ERROR);
    REQUIRE(source == 0);
}

TEST_CASE("Single-hop UDP connect rejects multicast destinations", "[core][platform][udp]") {
    const auto address = GENERATE("239.0.0.1", "ff02::1", "::ffff:239.0.0.1");
    Platform::UdpSocket sender;
    std::string error;
    REQUIRE(sender.connect({.address = address, .port = kMulticastPort, .singleHop = true}, error) == Result::ERROR);
    REQUIRE_FALSE(sender.open());
    REQUIRE_FALSE(error.empty());
}

TEST_CASE("Single-hop UDP connect enforces TTL 1 on IPv4-mapped and IPv6 destinations",
          "[core][platform][udp]") {
    SECTION("IPv4-mapped IPv6 destination normalizes to IPv4 TTL 1") {
        UdpPeer peer(AF_INET);
#if !defined(JST_OS_WINDOWS) && defined(IP_RECVTTL)
        const int enabled = 1;
        REQUIRE(setsockopt(peer.receiver.handle,
                           IPPROTO_IP,
                           IP_RECVTTL,
                           reinterpret_cast<const char*>(&enabled),
                           sizeof(enabled)) == 0);
#endif

        Platform::UdpSocket sender;
        std::string error;
        REQUIRE(sender.connect({
            .address = "::ffff:127.0.0.1",
            .port = peer.config.port,
            .singleHop = true,
        }, error) == Result::SUCCESS);

        U16 sourcePort = 0;
        std::string localAddress;
        REQUIRE(sender.localPort(sourcePort, &localAddress) == Result::SUCCESS);
        REQUIRE(sourcePort != 0);
        REQUIRE(localAddress == "127.0.0.1");

        const char payload = 'h';
        REQUIRE(sender.send(&payload, 1) == Result::SUCCESS);

#if !defined(JST_OS_WINDOWS) && defined(IP_RECVTTL)
        char received = 0;
        iovec buffer{&received, 1};
        alignas(cmsghdr) std::array<U8, kControlBufferBytes> control{};
        msghdr message{};
        message.msg_iov = &buffer;
        message.msg_iovlen = 1;
        message.msg_control = control.data();
        message.msg_controllen = control.size();
        REQUIRE(::recvmsg(peer.receiver.handle, &message, 0) == 1);
        REQUIRE(received == payload);

        bool foundTtl = false;
        I32 packetTtl = 0;
        for (auto* header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header)) {
#if defined(__linux__)
            if (header->cmsg_level == IPPROTO_IP &&
                header->cmsg_type == IP_TTL &&
                header->cmsg_len >= CMSG_LEN(sizeof(I32))) {
                std::memcpy(&packetTtl, CMSG_DATA(header), sizeof(packetTtl));
                foundTtl = true;
                break;
            }
#elif defined(JST_OS_MAC) || defined(__FreeBSD__)
            if (header->cmsg_level == IPPROTO_IP &&
                header->cmsg_type == IP_RECVTTL &&
                header->cmsg_len >= CMSG_LEN(sizeof(U8))) {
                U8 ttlByte = 0;
                std::memcpy(&ttlByte, CMSG_DATA(header), sizeof(ttlByte));
                packetTtl = static_cast<I32>(ttlByte);
                foundTtl = true;
                break;
            }
#endif
        }
        REQUIRE(foundTtl);
        REQUIRE(packetTtl == 1);
#else
        char received = 0;
        REQUIRE(::recvfrom(peer.receiver.handle, &received, 1, 0, nullptr, nullptr) == 1);
        REQUIRE(received == payload);
#endif
    }

    SECTION("IPv6 destination enforces unicast hop limit 1") {
        UdpPeer peer(AF_INET6);
#if !defined(JST_OS_WINDOWS) && defined(IPV6_RECVHOPLIMIT) && defined(IPV6_HOPLIMIT)
        const int enabled = 1;
        REQUIRE(setsockopt(peer.receiver.handle,
                           IPPROTO_IPV6,
                           IPV6_RECVHOPLIMIT,
                           reinterpret_cast<const char*>(&enabled),
                           sizeof(enabled)) == 0);
#endif

        Platform::UdpSocket sender;
        std::string error;
        REQUIRE(sender.connect({
            .address = "::1",
            .port = peer.config.port,
            .singleHop = true,
        }, error) == Result::SUCCESS);

        const char payload = '6';
        REQUIRE(sender.send(&payload, 1) == Result::SUCCESS);

#if !defined(JST_OS_WINDOWS) && defined(IPV6_RECVHOPLIMIT) && defined(IPV6_HOPLIMIT)
        char received = 0;
        iovec buffer{&received, 1};
        alignas(cmsghdr) std::array<U8, kControlBufferBytes> control{};
        msghdr message{};
        message.msg_iov = &buffer;
        message.msg_iovlen = 1;
        message.msg_control = control.data();
        message.msg_controllen = control.size();
        REQUIRE(::recvmsg(peer.receiver.handle, &message, 0) == 1);
        REQUIRE(received == payload);

        bool foundHopLimit = false;
        I32 hopLimit = 0;
        for (auto* header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header)) {
            if (header->cmsg_level == IPPROTO_IPV6 &&
                header->cmsg_type == IPV6_HOPLIMIT &&
                header->cmsg_len >= CMSG_LEN(sizeof(I32))) {
                std::memcpy(&hopLimit, CMSG_DATA(header), sizeof(hopLimit));
                foundHopLimit = true;
                break;
            }
        }
        REQUIRE(foundHopLimit);
        REQUIRE(hopLimit == 1);
#else
        char received = 0;
        REQUIRE(::recvfrom(peer.receiver.handle, &received, 1, 0, nullptr, nullptr) == 1);
        REQUIRE(received == payload);
#endif
    }
}

TEST_CASE("UDP interface enumeration reports valid link speed metadata", "[core][platform][udp]") {
    std::vector<Platform::UdpSocket::Interface> interfaces;
    REQUIRE(Platform::UdpSocket::ListInterfaces(interfaces) == Result::SUCCESS);
    REQUIRE_FALSE(interfaces.empty());

    bool foundLoopback = false;
    for (const auto& entry : interfaces) {
        REQUIRE_FALSE(entry.name.empty());
        REQUIRE_FALSE(entry.addresses.empty());
        REQUIRE(entry.speedMbps < std::numeric_limits<U32>::max());
        if (std::ranges::find(entry.addresses, std::string("127.0.0.1")) != entry.addresses.end()) {
            foundLoopback = true;
#if defined(__linux__)
            REQUIRE(entry.speedMbps == 0);
#endif
        }
#if defined(__linux__)
        std::ifstream speedFile("/sys/class/net/" + entry.name + "/speed");
        I64 expectedMbps = 0;
        if (speedFile >> expectedMbps && expectedMbps > 0 && expectedMbps < std::numeric_limits<U32>::max()) {
            REQUIRE(entry.speedMbps == static_cast<U64>(expectedMbps));
        }
#endif
    }
    REQUIRE(foundLoopback);
}

TEST_CASE("UDP private address detection classifies RFC 1918, ULA, and loopback ranges",
          "[core][platform][udp]") {
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("10.0.0.1"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("172.16.0.1"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("172.31.255.254"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("192.168.1.10"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("fc00::1"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("fd12:3456::1"));

    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("172.15.255.255"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("172.32.0.0"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("8.8.8.8"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("fe80::1"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("2001:db8::1"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("localhost"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress(""));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress(std::string("10.0.0.1") + '\0' + "extra"));

    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("127.0.0.1"));
    REQUIRE_FALSE(Platform::UdpSocket::IsPrivateAddress("::1"));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("127.0.0.1", true));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("127.0.0.2", true));
    REQUIRE(Platform::UdpSocket::IsPrivateAddress("::1", true));
}

TEST_CASE("Connected UDP sockets preserve datagrams and can change destinations",
          "[core][platform][udp]") {
    const auto family = GENERATE(AF_INET, AF_INET6);
    UdpPeer first(family);
    UdpPeer second(family);
    std::string error;
    for (const auto* peer : {&first, &second}) {
        REQUIRE(first.sender.connect(peer->config, error) == Result::SUCCESS);
        REQUIRE(first.sender.open());
        for (const int size : {0, 1, 1472}) {
            const std::array<char, 1472> payload{'u', 'd', 'p'};
            REQUIRE(first.sender.send(payload.data(), size) == Result::SUCCESS);
            std::array<char, 1472> received{};
            REQUIRE(::recvfrom(peer->receiver.handle, received.data(), static_cast<int>(received.size()), 0,
                               nullptr, nullptr) == size);
            REQUIRE(std::equal(payload.begin(), payload.begin() + size, received.begin()));
        }
    }

    const std::vector<char> oversized(kOversizedDatagramBytes);
    REQUIRE(first.sender.send(oversized.data(), oversized.size()) == Result::ERROR);
    const char payload = 'u';
    REQUIRE(first.sender.send(&payload, 1) == Result::SUCCESS);
    char received = 0;
    REQUIRE(::recvfrom(second.receiver.handle, &received, 1, 0, nullptr, nullptr) == 1);
    REQUIRE(received == payload);

    first.sender.close();
    REQUIRE_FALSE(first.sender.open());
    REQUIRE(first.sender.send(&payload, 1) == Result::ERROR);
}

TEST_CASE("A UDP listener can pin the source address and port after binding", "[core][platform][udp]") {
    const auto address = GENERATE("127.0.0.1", "::1");
    const bool isIpv4 = std::string_view(address) == "127.0.0.1";
    constexpr U64 kTimeoutMilliseconds = 500;
    Platform::UdpSocket listener;
    Platform::UdpSocket sender;
    Platform::UdpSocket other;
    std::string error;
    U16 port = 0;
    REQUIRE(listener.bind({.address = address, .timeoutMilliseconds = kTimeoutMilliseconds}, error) == Result::SUCCESS);
    REQUIRE(listener.localPort(port) == Result::SUCCESS);
    const Platform::UdpSocket::Config config{.address = address, .port = port, .singleHop = true};
    REQUIRE(sender.connect(config, error) == Result::SUCCESS);
    REQUIRE(other.connect(config, error) == Result::SUCCESS);
    std::string local;
    U16 source = 0;
    REQUIRE(sender.localPort(source, &local) == Result::SUCCESS);
    REQUIRE(local == address);
    REQUIRE(listener.filterSource("localhost", source) == Result::ERROR);
    REQUIRE(listener.filterSource(local, 0) == Result::ERROR);
    REQUIRE(listener.filterSource(std::string(local) + '\0', source) == Result::ERROR);
    if (isIpv4) {
        REQUIRE(listener.filterSource("::1", source) == Result::ERROR);
        REQUIRE(listener.filterSource("::ffff:127.0.0.1", source) == Result::ERROR);
    } else {
        REQUIRE(listener.filterSource("127.0.0.1", source) == Result::ERROR);
        REQUIRE(listener.filterSource("::ffff:127.0.0.1", source) == Result::ERROR);
        REQUIRE(listener.filterSource("fe80::1%1", source) == Result::SUCCESS);
    }

    const std::string mismatchedAddress = isIpv4 ? "127.0.0.2" : "fc00::1";
    REQUIRE(listener.filterSource(mismatchedAddress, source) == Result::SUCCESS);
    U8 data = 0;
    U64 received = 0;
    REQUIRE(sender.send("m", 1) == Result::SUCCESS);
    REQUIRE(listener.receive(&data, 1, received) == Result::SKIP);
    REQUIRE(received == 0);

    REQUIRE(listener.filterSource(local, source) == Result::SUCCESS);
    REQUIRE(other.send("x", 1) == Result::SUCCESS);
    REQUIRE(listener.receive(&data, 1, received) == Result::SKIP);
    REQUIRE(received == 0);
    REQUIRE(sender.send("y", 1) == Result::SUCCESS);
    REQUIRE(listener.receive(&data, 1, received) == Result::SUCCESS);
    REQUIRE(received == 1);
    REQUIRE(data == 'y');

    REQUIRE(listener.bind({.address = address, .timeoutMilliseconds = kTimeoutMilliseconds}, error) == Result::SUCCESS);
    REQUIRE(listener.localPort(port) == Result::SUCCESS);
    REQUIRE(other.connect({.address = address, .port = port, .singleHop = true}, error) == Result::SUCCESS);
    REQUIRE(other.send("z", 1) == Result::SUCCESS);
    REQUIRE(listener.receive(&data, 1, received) == Result::SUCCESS);
    REQUIRE(received == 1);
    REQUIRE(data == 'z');
}

TEST_CASE("A dual-stack wildcard IPv6 UDP listener accepts IPv4 and IPv6 source filters",
          "[core][platform][udp]") {
    constexpr U64 kTimeoutMilliseconds = 500;
    Platform::UdpSocket listener;
    Platform::UdpSocket ipv4Sender;
    std::string error;
    U16 port = 0;
    if (listener.bind({.address = "::", .timeoutMilliseconds = kTimeoutMilliseconds}, error) != Result::SUCCESS) {
        SKIP("Wildcard IPv6 UDP bind is unavailable in this environment.");
    }
    REQUIRE(listener.localPort(port) == Result::SUCCESS);
    REQUIRE(ipv4Sender.connect({.address = "127.0.0.1", .port = port, .singleHop = true}, error) == Result::SUCCESS);

    U16 source = 0;
    REQUIRE(ipv4Sender.localPort(source) == Result::SUCCESS);

    U8 probe = 0;
    U64 probeBytes = 0;
    REQUIRE(ipv4Sender.send("p", 1) == Result::SUCCESS);
    if (listener.receive(&probe, 1, probeBytes) != Result::SUCCESS) {
        SKIP("Wildcard IPv6 socket did not receive IPv4 loopback traffic in this environment.");
    }
    REQUIRE(probeBytes == 1);
    REQUIRE(probe == 'p');

    REQUIRE(listener.filterSource("127.0.0.1", source) == Result::SUCCESS);

    U8 data = 0;
    U64 received = 0;
    REQUIRE(ipv4Sender.send("d", 1) == Result::SUCCESS);
    REQUIRE(listener.receive(&data, 1, received) == Result::SUCCESS);
    REQUIRE(received == 1);
    REQUIRE(data == 'd');
    REQUIRE(listener.filterSource("::1", source) == Result::SUCCESS);
}

TEST_CASE("Connected UDP sockets accept replies only from their peer",
          "[core][platform][udp]") {
    const auto family = GENERATE(AF_INET, AF_INET6);
    UdpPeer peer(family);
    NativeSocket other(family);
    std::string error;
    REQUIRE(peer.sender.connect(peer.config, error) == Result::SUCCESS);
    const char payload = 'u';
    REQUIRE(peer.sender.send(&payload, 1) == Result::SUCCESS);

    sockaddr_storage source{};
    SocketLength length = sizeof(source);
    char received = 0;
    REQUIRE(::recvfrom(peer.receiver.handle, &received, 1, 0,
                       reinterpret_cast<sockaddr*>(&source), &length) == 1);
    const char unexpected = 'x';
    REQUIRE(::sendto(other.handle, &unexpected, 1, 0,
                     reinterpret_cast<const sockaddr*>(&source), length) == 1);
    REQUIRE(::sendto(peer.receiver.handle, &payload, 1, 0,
                     reinterpret_cast<const sockaddr*>(&source), length) == 1);
    U64 size = 0;
    REQUIRE(peer.sender.receive(&received, 1, size) == Result::SUCCESS);
    REQUIRE(size == 1);
    REQUIRE(received == payload);
}

TEST_CASE("UDP binding and failed setup clear the connected state",
          "[core][platform][udp]") {
    UdpPeer peer(AF_INET);
    std::string error;
    REQUIRE(peer.sender.connect(peer.config, error) == Result::SUCCESS);

    SECTION("binding replaces the connected socket") {
        REQUIRE(peer.sender.bind({.address = "127.0.0.1"}, error) == Result::SUCCESS);
        REQUIRE(peer.sender.open());
    }
    SECTION("failed connection setup closes the socket") {
        auto config = peer.config;
        config.interfaceName = "cyberether-missing-interface";
        REQUIRE(peer.sender.connect(config, error) == Result::ERROR);
        REQUIRE_FALSE(peer.sender.open());
        REQUIRE_FALSE(error.empty());
    }

    const char payload = 'u';
    REQUIRE(peer.sender.send(&payload, 1) == Result::ERROR);
}

TEST_CASE("WebSocket client URL normalization validates schemes and paths",
          "[core][platform][websocket]") {
    std::string normalized;
    REQUIRE(Platform::WebSocket::Client::NormalizeUrl("ws://127.0.0.1:8080", normalized));
    REQUIRE(normalized == "ws://127.0.0.1:8080/");
    REQUIRE(Platform::WebSocket::Client::NormalizeUrl("wss://example.com?token=1", normalized));
    REQUIRE(normalized == "wss://example.com/?token=1");
    REQUIRE(Platform::WebSocket::Client::NormalizeUrl("wss://example.com/stream", normalized));
    REQUIRE(normalized == "wss://example.com/stream");

    REQUIRE_FALSE(Platform::WebSocket::Client::NormalizeUrl("http://example.com", normalized));
    REQUIRE(normalized.empty());
    REQUIRE_FALSE(Platform::WebSocket::Client::NormalizeUrl("ws://", normalized));
    REQUIRE_FALSE(Platform::WebSocket::Client::NormalizeUrl("ws:///path", normalized));
    REQUIRE_FALSE(Platform::WebSocket::Client::NormalizeUrl("ws://example.com/path#frag", normalized));
}

TEST_CASE("WebSocket client interruption before connect aborts without connecting",
          "[core][platform][websocket]") {
    if (!kWebSocketClientSupported) {
        SKIP("WebSocket client is unavailable in this build.");
    }

    NativeTcpListener listener;
    Platform::WebSocket::Client client({
        .url = "ws://127.0.0.1:" + std::to_string(listener.port) + "/link",
        .connectTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        .readTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
    });
    REQUIRE(client.valid());

    client.interrupt();
    const auto connection = client.connect();
    REQUIRE_FALSE(connection);
    REQUIRE(connection.status == -1);
    REQUIRE(connection.error == "Interrupted");

    NativeTcpSocket unexpectedPeer;
    REQUIRE(listener.accept(unexpectedPeer, kNoConnectionWaitMilliseconds) == Result::TIMEOUT);
}

TEST_CASE("WebSocket client interruption aborts an in-flight handshake promptly",
          "[core][platform][websocket]") {
    if (!kWebSocketClientSupported) {
        SKIP("WebSocket client is unavailable in this build.");
    }

    NativeTcpListener listener;
    Platform::WebSocket::Client client({
        .url = "ws://127.0.0.1:" + std::to_string(listener.port) + "/link",
        .connectTimeoutSeconds = kWebSocketConnectTimeoutSeconds,
        .readTimeoutSeconds = kWebSocketConnectTimeoutSeconds,
        .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
    });
    REQUIRE(client.valid());

    std::promise<Result> acceptedPromise;
    auto acceptedFuture = acceptedPromise.get_future();
    ReleaseSignal releaseServer;
    ScopedThread serverWorker(std::thread([&]() {
        NativeTcpSocket peer;
        const Result accepted = listener.accept(peer, kTcpTimeoutMilliseconds);
        acceptedPromise.set_value(accepted);
        releaseServer.future.wait();
        peer.close();
    }), &releaseServer);

    std::promise<Platform::WebSocket::Client::Connection> connectPromise;
    auto connectFuture = connectPromise.get_future();
    ScopedThread clientWorker(std::thread([&]() {
        connectPromise.set_value(client.connect());
    }));

    const auto acceptWait = acceptedFuture.wait_for(kBoundedCompletionWait);
    const Result acceptResult = acceptWait == std::future_status::ready ? acceptedFuture.get() : Result::TIMEOUT;
    if (acceptResult == Result::SUCCESS) {
        client.interrupt();
    }
    const auto connectWait = connectFuture.wait_for(kBoundedCompletionWait);
    releaseServer.release();
    clientWorker.join();
    serverWorker.join();

    REQUIRE(acceptWait == std::future_status::ready);
    REQUIRE(acceptResult == Result::SUCCESS);
    REQUIRE(connectWait == std::future_status::ready);
    const auto connection = connectFuture.get();
    REQUIRE_FALSE(connection);
    REQUIRE(connection.status == -1);
    REQUIRE(connection.error == "Interrupted");
    REQUIRE_FALSE(client.open());
}

TEST_CASE("WebSocket client failures and closure leave reused descriptors on connected streams intact",
          "[core][platform][websocket]") {
    if (!kWebSocketClientSupported) {
        SKIP("WebSocket client is unavailable in this build.");
    }

    NativeTcpListener unrelatedListener;

    SECTION("rejected upgrade and overlapping interruption leave a reused connected stream readable") {
        NativeTcpListener rejectListener;
        Platform::WebSocket::Client rejected({
            .url = "ws://127.0.0.1:" + std::to_string(rejectListener.port) + "/link",
            .connectTimeoutSeconds = kWebSocketShortTimeoutSeconds,
            .readTimeoutSeconds = kWebSocketShortTimeoutSeconds,
            .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        });
        REQUIRE(rejected.valid());

        std::promise<Result> rejectAcceptedPromise;
        auto rejectAcceptedFuture = rejectAcceptedPromise.get_future();
        ScopedThread rejectServer(std::thread([&]() {
            NativeTcpSocket peer;
            const Result accepted = rejectListener.accept(peer, kTcpTimeoutMilliseconds);
            rejectAcceptedPromise.set_value(accepted);
            if (accepted != Result::SUCCESS) {
                return;
            }
            (void)peer.readHttpRequest();
            (void)peer.sendAll("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            peer.close();
        }));

        const auto rejectedConnection = rejected.connect();
        rejectServer.join();
        REQUIRE(rejectAcceptedFuture.get() == Result::SUCCESS);
        REQUIRE_FALSE(rejectedConnection);
        REQUIRE(rejectedConnection.status == kHttpForbiddenStatus);

        VerifyReusePoolIntact(unrelatedListener, rejected);
    }

    SECTION("overlapping interruption during peer closure leaves a reused connected stream readable") {
        NativeTcpListener raceListener;
        Platform::WebSocket::Client raced({
            .url = "ws://127.0.0.1:" + std::to_string(raceListener.port) + "/link",
            .connectTimeoutSeconds = kWebSocketConnectTimeoutSeconds,
            .readTimeoutSeconds = kWebSocketConnectTimeoutSeconds,
            .writeTimeoutSeconds = kWebSocketShortTimeoutSeconds,
        });
        REQUIRE(raced.valid());

        std::promise<Result> acceptedPromise;
        auto acceptedFuture = acceptedPromise.get_future();
        std::promise<void> peerClosedPromise;
        auto peerClosedFuture = peerClosedPromise.get_future();
        ScopedThread raceServer(std::thread([&]() {
            NativeTcpSocket peer;
            const Result accepted = raceListener.accept(peer, kTcpTimeoutMilliseconds);
            acceptedPromise.set_value(accepted);
            if (accepted == Result::SUCCESS) {
                (void)peer.readHttpRequest();
                peer.close();
            }
            peerClosedPromise.set_value();
        }));

        std::promise<Platform::WebSocket::Client::Connection> connectPromise;
        auto connectFuture = connectPromise.get_future();
        ScopedThread raceClient(std::thread([&]() {
            connectPromise.set_value(raced.connect());
        }));

        const auto acceptWait = acceptedFuture.wait_for(kBoundedCompletionWait);
        const Result acceptResult = acceptWait == std::future_status::ready ? acceptedFuture.get() : Result::TIMEOUT;
        const auto closeWait = peerClosedFuture.wait_for(kBoundedCompletionWait);
        raced.interrupt();
        const auto connectWait = connectFuture.wait_for(kBoundedCompletionWait);
        raceClient.join();
        raceServer.join();

        REQUIRE(acceptWait == std::future_status::ready);
        REQUIRE(acceptResult == Result::SUCCESS);
        REQUIRE(closeWait == std::future_status::ready);
        REQUIRE(connectWait == std::future_status::ready);
        REQUIRE_FALSE(connectFuture.get());

        VerifyReusePoolIntact(unrelatedListener, raced);
    }

    SECTION("successful WebSocket close and descriptor release leave a reused connected stream readable") {
        VerifyClosedWebSocketReuse(unrelatedListener);
    }

    SECTION("interruption wakes a blocked WebSocket read promptly") {
        VerifyBlockedWebSocketReadInterrupt();
    }
}
