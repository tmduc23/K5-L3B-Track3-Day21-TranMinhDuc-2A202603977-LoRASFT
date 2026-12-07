# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở mode `decision`, chỉ 37 / 1194 token (khoảng 3.1%) mang loss: đúng khối `<tool_call>` gọi `assign_vehicle` cùng `<|im_end|>` của quyết định cuối; system prompt, câu của người dùng, hai lượt gọi tool trước và cả khối `<think></think>` rỗng đều chỉ là context.
Các `<tool_response>` (kết quả `get_shipment`, `find_vehicles`) bị loại khỏi loss vì đó là dữ liệu do database trả về, không phải thứ model phải sinh ra; nếu train lên chúng, model sẽ học cách tự viết ra kết quả tool thay vì chờ tool chạy, tức là bịa observation.
Với mode `everything`, cả 1194 / 1194 token đều mang loss, gồm cả tool result và system prompt dài, nên tín hiệu của quyết định thật bị pha loãng khoảng 30 lần và model tốn công học thuộc prompt cố định.
Kiểm tra prefix cho kết quả `True`: prompt lúc inference trùng đúng phần đầu của text lúc train, nên model được train đúng trên định dạng mà nó sẽ gặp khi chạy.
Khi render cả trajectory một lần thì chỉ 1/4 lượt có prompt là prefix, đó là lý do pipeline tách mỗi quyết định thành một dòng riêng.
