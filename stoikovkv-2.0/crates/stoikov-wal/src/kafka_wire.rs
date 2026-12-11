//! Pure-Rust Kafka / Redpanda Binary Wire-Protocol Client (`stoikov-wal::kafka_wire`).
//!
//! Zero C (`librdkafka`), zero JVM. Speaks standard Kafka TCP binary framing:
//! - `ApiVersions` (API key `18`, v0) broker handshake
//! - `Produce` (API key `0`, v0) with Kafka v0 `MessageSet` + IEEE CRC32 integrity check
//!
//! Compatible with Apache Kafka and Redpanda brokers without external native libraries.

use crc32fast::Hasher as Crc32Hasher;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Duration;
use stoikov_core::{StoikovError, StoikovResult};

const API_KEY_PRODUCE: i16 = 0;
const API_KEY_API_VERSIONS: i16 = 18;

/// Encodes a Kafka `ApiVersions` (v0) request frame (including 4-byte length prefix).
pub fn encode_api_versions_request(correlation_id: i32, client_id: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(16 + client_id.len());
    body.extend_from_slice(&API_KEY_API_VERSIONS.to_be_bytes());
    body.extend_from_slice(&0i16.to_be_bytes()); // api_version = 0
    body.extend_from_slice(&correlation_id.to_be_bytes());
    write_kafka_string(&mut body, client_id);
    frame_with_length(&body)
}

/// Encodes a Kafka `Produce` (v0) request frame for a batch of `(key, value)` records on `(topic, partition)`.
pub fn encode_produce_v0_request(
    correlation_id: i32,
    client_id: &str,
    topic: &str,
    partition: i32,
    records: &[(&[u8], &[u8])],
    acks: i16,
    timeout_ms: i32,
) -> Vec<u8> {
    // Build Kafka v0 MessageSet
    let mut msg_set = Vec::new();
    for (idx, &(key, val)) in records.iter().enumerate() {
        let mut msg_payload = Vec::with_capacity(10 + key.len() + val.len());
        msg_payload.push(0u8); // magic = 0
        msg_payload.push(0u8); // attributes = 0 (uncompressed)
        write_kafka_bytes(&mut msg_payload, key);
        write_kafka_bytes(&mut msg_payload, val);

        let mut crc = Crc32Hasher::new();
        crc.update(&msg_payload);
        let crc_val = crc.finalize();

        let message_size = (4 + msg_payload.len()) as i32;
        msg_set.extend_from_slice(&(idx as i64).to_be_bytes()); // offset
        msg_set.extend_from_slice(&message_size.to_be_bytes());
        msg_set.extend_from_slice(&crc_val.to_be_bytes());
        msg_set.extend_from_slice(&msg_payload);
    }

    let mut body = Vec::with_capacity(64 + topic.len() + client_id.len() + msg_set.len());
    body.extend_from_slice(&API_KEY_PRODUCE.to_be_bytes());
    body.extend_from_slice(&0i16.to_be_bytes()); // api_version = 0
    body.extend_from_slice(&correlation_id.to_be_bytes());
    write_kafka_string(&mut body, client_id);

    body.extend_from_slice(&acks.to_be_bytes());
    body.extend_from_slice(&timeout_ms.to_be_bytes());
    body.extend_from_slice(&1i32.to_be_bytes()); // 1 topic
    write_kafka_string(&mut body, topic);
    body.extend_from_slice(&1i32.to_be_bytes()); // 1 partition
    body.extend_from_slice(&partition.to_be_bytes());
    body.extend_from_slice(&(msg_set.len() as i32).to_be_bytes());
    body.extend_from_slice(&msg_set);

    frame_with_length(&body)
}

/// Decodes a Kafka `Produce` v0 response payload (after the 4-byte length prefix), returning
/// `(correlation_id, error_code, base_offset)`.
pub fn decode_produce_v0_response(payload: &[u8]) -> StoikovResult<(i32, i16, i64)> {
    if payload.len() < 8 {
        return Err(StoikovError::Validation(
            "truncated Kafka ProduceResponse".into(),
        ));
    }
    let corr_id = i32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let n_topics = i32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    if n_topics < 1 {
        return Err(StoikovError::Validation(
            "empty Kafka ProduceResponse topic list".into(),
        ));
    }
    let mut pos = 8usize;
    if pos + 2 > payload.len() {
        return Err(StoikovError::Validation("truncated topic name len".into()));
    }
    let tlen = i16::from_be_bytes([payload[pos], payload[pos + 1]]) as usize;
    pos += 2 + tlen;
    if pos + 4 + 4 + 2 + 8 > payload.len() {
        return Err(StoikovError::Validation(
            "truncated partition response".into(),
        ));
    }
    // skip n_partitions (4B) and partition_id (4B)
    pos += 8;
    let err_code = i16::from_be_bytes([payload[pos], payload[pos + 1]]);
    pos += 2;
    let base_offset = i64::from_be_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
        payload[pos + 4],
        payload[pos + 5],
        payload[pos + 6],
        payload[pos + 7],
    ]);
    Ok((corr_id, err_code, base_offset))
}

fn write_kafka_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as i16).to_be_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kafka_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    buf.extend_from_slice(&(b.len() as i32).to_be_bytes());
    buf.extend_from_slice(b);
}

fn frame_with_length(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as i32).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// Lightweight synchronous Kafka/Redpanda TCP wire client.
pub struct KafkaWireClient {
    addr: SocketAddr,
    client_id: String,
    timeout: Duration,
    corr_seq: AtomicI32,
}

impl KafkaWireClient {
    pub fn connect_probe(
        bootstrap: &str,
        client_id: &str,
        timeout: Duration,
    ) -> StoikovResult<Self> {
        let first = bootstrap.split(',').next().unwrap_or("").trim();
        let addr = first
            .to_socket_addrs()
            .map_err(|e| {
                StoikovError::BackendUnavailable(format!("invalid kafka bootstrap '{first}': {e}"))
            })?
            .next()
            .ok_or_else(|| {
                StoikovError::BackendUnavailable("no resolved kafka bootstrap address".into())
            })?;

        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| StoikovError::BackendUnavailable(format!("kafka connect failed: {e}")))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let req = encode_api_versions_request(1, client_id);
        stream.write_all(&req).map_err(|e| {
            StoikovError::BackendUnavailable(format!("kafka handshake write failed: {e}"))
        })?;
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).map_err(|e| {
            StoikovError::BackendUnavailable(format!("kafka handshake read failed: {e}"))
        })?;
        let resp_len = i32::from_be_bytes(len_buf) as usize;
        if resp_len > 4 * 1024 * 1024 {
            return Err(StoikovError::Security(
                "oversized kafka handshake response".into(),
            ));
        }
        let mut resp = vec![0u8; resp_len];
        stream.read_exact(&mut resp).map_err(|e| {
            StoikovError::BackendUnavailable(format!("kafka handshake body failed: {e}"))
        })?;

        Ok(Self {
            addr,
            client_id: client_id.to_string(),
            timeout,
            corr_seq: AtomicI32::new(2),
        })
    }

    pub fn produce_batch(
        &self,
        topic: &str,
        partition: i32,
        records: &[(&[u8], &[u8])],
    ) -> StoikovResult<i64> {
        let corr = self.corr_seq.fetch_add(1, Ordering::Relaxed);
        let frame =
            encode_produce_v0_request(corr, &self.client_id, topic, partition, records, 1, 2000);

        let mut stream = TcpStream::connect_timeout(&self.addr, self.timeout).map_err(|e| {
            StoikovError::BackendUnavailable(format!("kafka produce connect failed: {e}"))
        })?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        stream.write_all(&frame)?;
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let resp_len = i32::from_be_bytes(len_buf) as usize;
        if resp_len > 4 * 1024 * 1024 {
            return Err(StoikovError::Security(
                "oversized kafka produce response".into(),
            ));
        }
        let mut resp = vec![0u8; resp_len];
        stream.read_exact(&mut resp)?;
        let (resp_corr, err_code, base_offset) = decode_produce_v0_response(&resp)?;
        if resp_corr != corr {
            return Err(StoikovError::Validation(
                "kafka correlation_id mismatch".into(),
            ));
        }
        if err_code != 0 {
            return Err(StoikovError::BackendUnavailable(format!(
                "kafka broker returned error_code={err_code}"
            )));
        }
        Ok(base_offset)
    }
}
