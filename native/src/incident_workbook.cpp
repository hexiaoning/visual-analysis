#include "incident_workbook.h"
#include <Windows.h>
#include <msopc.h>
#include <msxml6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <format>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>

namespace visual::incident {
namespace {
namespace fs=std::filesystem;
using Microsoft::WRL::ComPtr;

constexpr const wchar_t* relationshipPrefix=L"http://schemas.openxmlformats.org/officeDocument/2006/relationships/";
constexpr std::string_view sheetNamespace="http://schemas.openxmlformats.org/spreadsheetml/2006/main";

void check(HRESULT status,const char* message) {
    if(FAILED(status)) throw std::runtime_error(message);
}

struct Apartment {
    Apartment() {
        const auto result=CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
        check(result==RPC_E_CHANGED_MODE?S_OK:result,"无法初始化 Excel 工作簿组件。");
        uninitialize=SUCCEEDED(result);
    }
    ~Apartment() {if(uninitialize) CoUninitialize();}
    bool uninitialize{};
};

struct Bstr {
    BSTR value{};
    Bstr()=default;
    explicit Bstr(const wchar_t* text):value(SysAllocString(text)) {
        if(!value) throw std::bad_alloc();
    }
    ~Bstr() {SysFreeString(value);}
    std::wstring text() const {return value?std::wstring(value,SysStringLen(value)):std::wstring{};}
};

ComPtr<IOpcPart> relatedPart(IOpcPackage* package,IOpcRelationship* relation) {
    OPC_URI_TARGET_MODE mode{};
    check(relation->GetTargetMode(&mode),"无法读取工作簿关系。");
    if(mode!=OPC_URI_TARGET_MODE_INTERNAL) throw std::invalid_argument("工作簿必须引用本地工作表。");
    ComPtr<IOpcUri> source;
    ComPtr<IUri> target;
    ComPtr<IOpcPartUri> part;
    check(relation->GetSourceUri(&source),"无法读取工作簿部件地址。");
    check(relation->GetTargetUri(&target),"无法读取工作簿目标地址。");
    check(source->CombinePartUri(target.Get(),&part),"工作簿部件地址无效。");
    ComPtr<IOpcPartSet> parts;
    check(package->GetPartSet(&parts),"无法读取工作簿部件。");
    ComPtr<IOpcPart> result;
    check(parts->GetPart(part.Get(),&result),"工作簿部件缺失。");
    return result;
}

ComPtr<IOpcPart> partByType(IOpcPackage* package,IOpcRelationshipSet* relations,const wchar_t* kind) {
    const auto type=std::wstring(relationshipPrefix)+kind;
    ComPtr<IOpcRelationshipEnumerator> items;
    check(relations->GetEnumeratorForType(type.c_str(),&items),"无法读取工作簿关系。");
    BOOL hasNext=FALSE;
    check(items->MoveNext(&hasNext),"工作簿关系无效。");
    if(!hasNext) return {};
    ComPtr<IOpcRelationship> relation;
    check(items->GetCurrent(&relation),"无法读取工作簿关系。");
    return relatedPart(package,relation.Get());
}

ComPtr<IStream> contents(IOpcPart* part) {
    ComPtr<IStream> stream;
    check(part->GetContentStream(&stream),"无法读取工作簿内容。");
    STATSTG info{};
    check(stream->Stat(&info,STATFLAG_NONAME),"无法读取工作簿部件大小。");
    if(info.cbSize.QuadPart>128ULL*1024*1024) throw std::invalid_argument("Excel 部件超过可读取大小。");
    return stream;
}

ComPtr<IXMLDOMDocument3> xml(IOpcPart* part) {
    auto stream=contents(part);
    ComPtr<IXMLDOMDocument3> document;
    check(CoCreateInstance(__uuidof(DOMDocument60),nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&document)),
          "无法初始化 Excel XML 读取组件。");
    check(document->put_async(VARIANT_FALSE),"Excel XML 初始化失败。");
    check(document->put_validateOnParse(VARIANT_FALSE),"Excel XML 初始化失败。");
    check(document->put_resolveExternals(VARIANT_FALSE),"Excel XML 初始化失败。");
    check(document->put_preserveWhiteSpace(VARIANT_TRUE),"Excel XML 初始化失败。");
    VARIANT setting{};
    setting.vt=VT_BOOL;
    setting.boolVal=VARIANT_TRUE;
    Bstr prohibit(L"ProhibitDTD");
    check(document->setProperty(prohibit.value,setting),"Excel XML 初始化失败。");
    VARIANT input{};
    input.vt=VT_UNKNOWN;
    input.punkVal=stream.Get();
    VARIANT_BOOL loaded{};
    check(document->load(input,&loaded),"Excel 工作表 XML 不可读。");
    if(loaded!=VARIANT_TRUE) throw std::invalid_argument("Excel 工作表 XML 无效。");
    return document;
}

ComPtr<IXMLDOMNodeList> nodes(IXMLDOMNode* node,const wchar_t* path) {
    ComPtr<IXMLDOMNodeList> result;
    Bstr query(path);
    check(node->selectNodes(query.value,&result),"Excel 工作表结构无效。");
    return result;
}

ComPtr<IXMLDOMNode> node(IXMLDOMNode* owner,const wchar_t* path) {
    ComPtr<IXMLDOMNode> result;
    Bstr query(path);
    check(owner->selectSingleNode(query.value,&result),"Excel 工作表结构无效。");
    return result;
}

std::wstring nodeText(IXMLDOMNode* element) {
    if(!element) return {};
    Bstr value;
    check(element->get_text(&value.value),"Excel 单元格不可读。");
    return value.text();
}

std::wstring attribute(IXMLDOMNode* element,const wchar_t* name) {
    ComPtr<IXMLDOMNamedNodeMap> attributes;
    check(element->get_attributes(&attributes),"Excel 节点属性不可读。");
    if(!attributes) return {};
    Bstr key(name);
    ComPtr<IXMLDOMNode> property;
    check(attributes->getNamedItem(key.value,&property),"Excel 节点属性无效。");
    return nodeText(property.Get());
}

std::wstring textRuns(IXMLDOMNode* element) {
    const auto list=nodes(element,L"./*[local-name()='t'] | ./*[local-name()='r']/*[local-name()='t']");
    std::wstring result;
    for(;;) {
        ComPtr<IXMLDOMNode> entry;
        check(list->nextNode(&entry),"Excel 字符串不可读。");
        if(!entry) break;
        result+=nodeText(entry.Get());
    }
    return result;
}

std::vector<std::string> sharedStrings(IOpcPart* part) {
    if(!part) return {};
    const auto document=xml(part);
    const auto list=nodes(document.Get(),L"/*[local-name()='sst']/*[local-name()='si']");
    std::vector<std::string> result;
    for(;;) {
        ComPtr<IXMLDOMNode> entry;
        check(list->nextNode(&entry),"Excel 共享字符串不可读。");
        if(!entry) break;
        result.push_back(utf8(textRuns(entry.Get())));
    }
    return result;
}

size_t columnIndex(std::wstring_view cell) {
    size_t index=0;
    for(const auto ch:cell) {
        if(ch<L'A' || ch>L'Z') break;
        index=index*26+size_t(ch-L'A'+1);
        if(index>16384) throw std::invalid_argument("Excel 列超出范围。");
    }
    if(!index) throw std::invalid_argument("Excel 单元格列号无效。");
    return index-1;
}

std::string columnName(size_t index) {
    std::string name;
    for(++index;index;index=(index-1)/26) name.push_back(static_cast<char>('A'+(index-1)%26));
    std::reverse(name.begin(),name.end());
    return name;
}

size_t countValue(const std::string& input) {
    size_t value{};
    const auto parsed=std::from_chars(input.data(),input.data()+input.size(),value);
    if(parsed.ec!=std::errc{} || parsed.ptr!=input.data()+input.size()) throw std::invalid_argument("Excel 单元格索引无效。");
    return value;
}

std::map<size_t,std::string> formats(IOpcPart* part) {
    std::map<size_t,std::string> result;
    if(!part) return result;
    const auto doc=xml(part);
    std::map<size_t,std::string> codes;
    const auto num=nodes(doc.Get(),L"/*[local-name()='styleSheet']/*[local-name()='numFmts']/*[local-name()='numFmt']");
    for(;;) {
        ComPtr<IXMLDOMNode> entry;
        check(num->nextNode(&entry),"Excel 格式不可读。");
        if(!entry) break;
        codes[countValue(utf8(attribute(entry.Get(),L"numFmtId")))]=utf8(attribute(entry.Get(),L"formatCode"));
    }
    const auto styles=nodes(doc.Get(),L"/*[local-name()='styleSheet']/*[local-name()='cellXfs']/*[local-name()='xf']");
    for(size_t i=0;;++i) {
        ComPtr<IXMLDOMNode> entry;
        check(styles->nextNode(&entry),"Excel 样式不可读。");
        if(!entry) break;
        const auto id=utf8(attribute(entry.Get(),L"numFmtId"));
        if(!id.empty() && codes.contains(countValue(id))) result[i]=codes.at(countValue(id));
    }
    return result;
}

std::vector<SheetRow> readRows(IOpcPart* part,const Strings& strings,
                               const std::map<size_t,std::string>& styles,const std::atomic<bool>& cancel) {
    const auto document=xml(part);
    const auto items=nodes(document.Get(),L"/*[local-name()='worksheet']/*[local-name()='sheetData']/*[local-name()='row']");
    std::vector<SheetRow> result;
    size_t previous=0;
    while(!cancel) {
        ComPtr<IXMLDOMNode> rowNode;
        check(items->nextNode(&rowNode),"Excel 行不可读。");
        if(!rowNode) break;
        const auto rowNumber=utf8(attribute(rowNode.Get(),L"r"));
        SheetRow row{rowNumber.empty()?previous+1:countValue(rowNumber),{}};
        if(row.number<=previous || row.number>1048576) throw std::invalid_argument("Excel 行位置无效。");
        previous=row.number;
        const auto cells=nodes(rowNode.Get(),L"./*[local-name()='c']");
        size_t nextColumn=0;
        for(;;) {
            ComPtr<IXMLDOMNode> item;
            check(cells->nextNode(&item),"Excel 单元格不可读。");
            if(!item) break;
            const auto reference=attribute(item.Get(),L"r");
            const auto column=reference.empty()?nextColumn:columnIndex(reference);
            nextColumn=column+1;
            const auto type=utf8(attribute(item.Get(),L"t"));
            auto value=utf8(nodeText(node(item.Get(),L"./*[local-name()='v']").Get()));
            if(type=="s" && !value.empty()) {
                const auto index=countValue(value);
                if(index>=strings.size()) throw std::invalid_argument("Excel 共享字符串索引超出范围。");
                value=strings[index];
            } else if(type=="inlineStr") {
                const auto inlineValue=node(item.Get(),L"./*[local-name()='is']");
                if(inlineValue) value=utf8(textRuns(inlineValue.Get()));
            } else if(type=="e") value.clear();
            if(value.empty()) continue;
            std::string format;
            const auto style=utf8(attribute(item.Get(),L"s"));
            if(!style.empty()) {
                const auto found=styles.find(countValue(style));
                if(found!=styles.end()) format=found->second;
            }
            row.cells.push_back({column,std::move(value),type.empty() || type=="n",std::move(format)});
        }
        if(!row.cells.empty()) {
            std::ranges::sort(row.cells,{},&Cell::column);
            result.push_back(std::move(row));
        }
    }
    return result;
}

std::vector<Sheet> readXlsx(const fs::path& file,const std::atomic<bool>& cancel) {
    ComPtr<IOpcFactory> factory;
    check(CoCreateInstance(__uuidof(OpcFactory),nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory)),
          "无法初始化 Excel 工作簿组件。");
    ComPtr<IStream> stream;
    check(factory->CreateStreamOnFile(file.c_str(),OPC_STREAM_IO_READ,nullptr,FILE_ATTRIBUTE_NORMAL,&stream),
          "无法打开 Excel 文件。");
    ComPtr<IOpcPackage> package;
    check(factory->ReadPackageFromStream(stream.Get(),OPC_CACHE_ON_ACCESS,&package),"无法打开 Excel 工作簿。");
    ComPtr<IOpcRelationshipSet> roots,relations;
    check(package->GetRelationshipSet(&roots),"无法读取工作簿关系。");
    const auto workbook=partByType(package.Get(),roots.Get(),L"officeDocument");
    if(!workbook) throw std::invalid_argument("Excel 工作簿缺少主文档。");
    check(workbook->GetRelationshipSet(&relations),"无法读取工作表关系。");
    const auto meta=xml(workbook.Get());
    const auto preferences=node(meta.Get(),L"/*[local-name()='workbook']/*[local-name()='workbookPr']");
    const auto date=preferences?attribute(preferences.Get(),L"date1904"):std::wstring{};
    const auto strings=sharedStrings(partByType(package.Get(),relations.Get(),L"sharedStrings").Get());
    const auto styles=formats(partByType(package.Get(),relations.Get(),L"styles").Get());
    const auto sheets=nodes(meta.Get(),L"/*[local-name()='workbook']/*[local-name()='sheets']/*[local-name()='sheet']");
    std::vector<Sheet> output;
    while(!cancel) {
        ComPtr<IXMLDOMNode> sheet;
        check(sheets->nextNode(&sheet),"无法读取 Excel 工作表列表。");
        if(!sheet) break;
        const auto id=nodeText(node(sheet.Get(),L"@*[local-name()='id']").Get());
        if(id.empty()) continue;
        ComPtr<IOpcRelationship> relation;
        check(relations->GetRelationship(id.c_str(),&relation),"Excel 工作表关系无效。");
        LPWSTR rawType{};
        check(relation->GetRelationshipType(&rawType),"Excel 工作表关系无效。");
        const std::wstring type(rawType);
        CoTaskMemFree(rawType);
        if(!type.ends_with(L"/worksheet")) continue;
        const auto part=relatedPart(package.Get(),relation.Get());
        output.push_back({utf8(attribute(sheet.Get(),L"name")),readRows(part.Get(),strings,styles,cancel),
                          date==L"1" || date==L"true"});
    }
    return output;
}

class BiffReader {
public:
    using Bytes=std::span<const unsigned char>;

    explicit BiffReader(Bytes input) : input_(input) {}
    bool next() {
        if(offset_==input_.size()) return false;
        code=word(input_,offset_);
        const size_t size=word(input_,offset_+2);
        offset_+=4;
        if(size>input_.size()-offset_) fail();
        data=input_.subspan(offset_,size);
        offset_+=size;
        return true;
    }
    static unsigned word(Bytes bytes,size_t pos) {
        if(pos>bytes.size() || bytes.size()-pos<2) fail();
        return unsigned(bytes[pos]) | (unsigned(bytes[pos+1])<<8);
    }
    static uint32_t dword(Bytes bytes,size_t pos) {
        return uint32_t(word(bytes,pos)) | (uint32_t(word(bytes,pos+2))<<16);
    }
    static double number(Bytes bytes,size_t pos) {
        return std::bit_cast<double>(uint64_t(dword(bytes,pos)) | (uint64_t(dword(bytes,pos+4))<<32));
    }
    static double rk(uint32_t value) {
        const double number=value&2 ? double(std::bit_cast<int32_t>(value)>>2) :
            std::bit_cast<double>(uint64_t(value&~3u)<<32);
        return value&1 ? number/100. : number;
    }
    [[noreturn]] static void fail() { throw std::invalid_argument("旧版 Excel 数据损坏或格式不受支持。"); }
    unsigned code{};
    Bytes data;
private:
    Bytes input_;
    size_t offset_{};
};

class BiffStrings {
public:
    explicit BiffStrings(std::vector<BiffReader::Bytes> segments) : segments_(std::move(segments)) {}
    unsigned byte() {
        advance();
        return segments_[segment_][position_++];
    }
    unsigned word() {const auto low=byte();return low|(byte()<<8);}
    uint32_t dword() {const auto low=word();return low|(uint32_t(word())<<16);}
    std::string string(unsigned length) {
        const auto flags=byte();
        bool wideChar=(flags&1)!=0;
        const auto rich=flags&8?word():0u;
        const auto phonetic=flags&4?dword():0u;
        std::wstring decoded;
        decoded.reserve(length);
        for(unsigned i=0;i<length;++i) {
            if(advance()) wideChar=(byte()&1)!=0;
            if(wideChar && remaining()<2) BiffReader::fail();
            decoded.push_back(static_cast<wchar_t>(wideChar?word():byte()));
        }
        skip(uint64_t(rich)*4+phonetic);
        return utf8(decoded);
    }
private:
    bool advance() {
        const auto original=segment_;
        while(segment_<segments_.size() && !remaining()) {
            ++segment_;
            position_=0;
        }
        if(segment_>=segments_.size()) BiffReader::fail();
        return original!=segment_;
    }
    size_t remaining() const {return segments_[segment_].size()-position_;}
    void skip(uint64_t count) {
        while(count) {
            advance();
            const auto amount=std::min<uint64_t>(count,remaining());
            position_+=static_cast<size_t>(amount);
            count-=amount;
        }
    }
    std::vector<BiffReader::Bytes> segments_;
    size_t segment_{},position_{};
};

std::string numericText(double value) {
    if(!std::isfinite(value)) return {};
    std::array<char,64> result{};
    const auto converted=std::to_chars(result.data(),result.data()+result.size(),value,std::chars_format::general);
    if(converted.ec!=std::errc{}) BiffReader::fail();
    return {result.data(),converted.ptr};
}

std::vector<Sheet> readXls(const fs::path& file,const std::atomic<bool>& cancel) {
    ComPtr<IStorage> storage;
    check(StgOpenStorage(file.c_str(),nullptr,STGM_READ|STGM_SHARE_DENY_WRITE,nullptr,0,&storage),
          "无法读取旧版 Excel 文件。");
    ComPtr<IStream> stream;
    if(FAILED(storage->OpenStream(L"Workbook",nullptr,STGM_READ|STGM_SHARE_EXCLUSIVE,0,&stream)))
        check(storage->OpenStream(L"Book",nullptr,STGM_READ|STGM_SHARE_EXCLUSIVE,0,&stream),"旧版 Excel 缺少工作簿。");
    STATSTG info{};
    check(stream->Stat(&info,STATFLAG_NONAME),"无法读取旧版 Excel 文件大小。");
    if(info.cbSize.QuadPart>96ULL*1024*1024) throw std::invalid_argument("旧版 Excel 超过 96 MiB。");
    std::vector<unsigned char> bytes(static_cast<size_t>(info.cbSize.QuadPart));
    ULONG count{};
    check(stream->Read(bytes.data(),static_cast<ULONG>(bytes.size()),&count),"无法完整读取旧版 Excel。");
    if(count!=bytes.size()) BiffReader::fail();

    BiffReader reader(bytes);
    if(!reader.next() || reader.code!=0x0809 || BiffReader::word(reader.data,0)!=0x0600)
        throw std::invalid_argument("请使用 Excel 97–2003 格式的 .xls 或 .xlsx 工作簿。");
    std::vector<std::pair<size_t,std::string>> tables;
    std::map<unsigned,std::string> numFormats;
    std::vector<unsigned> cellFormats;
    Strings strings;
    bool date1904=false;
    bool haveRecord=reader.next();
    while(haveRecord && reader.code!=0x0a && !cancel) {
        const auto data=reader.data;
        switch(reader.code) {
        case 0x002f:
            throw std::invalid_argument("请先解除 Excel 工作簿密码保护。");
        case 0x0022:
            date1904=BiffReader::word(data,0)!=0;
            break;
        case 0x0085:
            if(data.size()>7 && data[5]==0) {
                BiffStrings name({data.subspan(7)});
                tables.emplace_back(BiffReader::dword(data,0),name.string(data[6]));
            }
            break;
        case 0x00e0:
            cellFormats.push_back(BiffReader::word(data,2));
            break;
        case 0x041e: {
            const auto format=BiffReader::word(data,0);
            BiffStrings text({data.subspan(2)});
            numFormats[format]=text.string(text.word());
            break;
        }
        case 0x00fc: {
            const auto unique=BiffReader::dword(data,4);
            if(unique>2000000) BiffReader::fail();
            std::vector<BiffReader::Bytes> segments{data.subspan(8)};
            while((haveRecord=reader.next()) && reader.code==0x003c) segments.push_back(reader.data);
            BiffStrings source(std::move(segments));
            strings.reserve(unique);
            for(uint32_t i=0;i<unique && !cancel;++i) strings.push_back(source.string(source.word()));
            continue;
        }
        default:
            break;
        }
        haveRecord=reader.next();
    }

    std::vector<Sheet> result;
    for(const auto& [offset,name]:tables) {
        if(cancel) break;
        if(offset>bytes.size()) BiffReader::fail();
        BiffReader sheet(std::span<const unsigned char>(bytes).subspan(offset));
        std::map<size_t,std::vector<Cell>> rows;
        std::optional<std::array<unsigned,3>> formulaText;
        const auto append=[&](unsigned r,unsigned c,unsigned xf,std::string value,bool numeric) {
            if(value.empty()) return;
            if(c>255) BiffReader::fail();
            std::string format;
            if(xf<cellFormats.size()) {
                const auto found=numFormats.find(cellFormats[xf]);
                if(found!=numFormats.end()) format=found->second;
            }
            rows[r+1].push_back({c,std::move(value),numeric,std::move(format)});
        };
        while(sheet.next() && sheet.code!=0x0a && !cancel) {
            const auto data=sheet.data;
            const auto cell=[&](std::string value,bool numeric) {
                append(BiffReader::word(data,0),BiffReader::word(data,2),BiffReader::word(data,4),std::move(value),numeric);
            };
            switch(sheet.code) {
            case 0x00fd: {
                const auto index=BiffReader::dword(data,6);
                if(index>=strings.size()) BiffReader::fail();
                cell(strings[index],false);
                break;
            }
            case 0x0203: cell(numericText(BiffReader::number(data,6)),true); break;
            case 0x027e: cell(numericText(BiffReader::rk(BiffReader::dword(data,6))),true); break;
            case 0x00bd: {
                if(data.size()<12 || (data.size()-6)%6) BiffReader::fail();
                const auto row=BiffReader::word(data,0);
                auto column=BiffReader::word(data,2);
                for(size_t pos=4;pos+6<=data.size()-2;pos+=6,++column) {
                    append(row,column,BiffReader::word(data,pos),
                           numericText(BiffReader::rk(BiffReader::dword(data,pos+2))),true);
                }
                break;
            }
            case 0x0204: {
                if(data.size()<8) BiffReader::fail();
                BiffStrings value({data.subspan(6)});
                cell(value.string(value.word()),false);
                break;
            }
            case 0x0006:
                if(BiffReader::word(data,12)!=0xffff) cell(numericText(BiffReader::number(data,6)),true);
                else if(data[6]==0) formulaText=std::array{BiffReader::word(data,0),BiffReader::word(data,2),BiffReader::word(data,4)};
                else if(data[6]==1) cell(data[8]?"TRUE":"FALSE",false);
                break;
            case 0x0207:
                if(formulaText) {
                    BiffStrings value({data});
                    const auto [row,column,xf]=*formulaText;
                    append(row,column,xf,value.string(value.word()),false);
                    formulaText.reset();
                }
                break;
            default: break;
            }
        }
        Sheet output{name,{},date1904};
        for(auto& [number,cells]:rows) {
            std::ranges::sort(cells,{},&Cell::column);
            output.rows.push_back({number,std::move(cells)});
        }
        result.push_back(std::move(output));
    }
    return result;
}

std::string displaySerial(double serial,bool date1904) {
    using namespace std::chrono;
    const auto epoch=date1904?sys_days{1904y/January/1}:serial<60.?sys_days{1899y/December/31}:sys_days{1899y/December/30};
    const auto full=epoch+seconds{static_cast<int64_t>(std::llround(serial*86400.))};
    const auto day=floor<days>(full);
    const year_month_day date(day);
    const hh_mm_ss time(full-day);
    return std::format("{:04}-{:02}-{:02} {:02}:{:02}:{:02}",int(date.year()),unsigned(date.month()),
                       unsigned(date.day()),time.hours().count(),time.minutes().count(),time.seconds().count());
}

}

const Cell& cellAt(const SheetRow& row,size_t column) {
    static const Cell empty{};
    const auto item=std::ranges::lower_bound(row.cells,column,{},&Cell::column);
    return item!=row.cells.end() && item->column==column?*item:empty;
}

std::string trim(std::string_view text) {
    const auto wide=textPath(text).native();
    constexpr std::wstring_view whitespace=L" \t\r\n\u00a0\u3000";
    const auto first=wide.find_first_not_of(whitespace);
    if(first==wide.npos) return {};
    return utf8(std::wstring_view(wide).substr(first,wide.find_last_not_of(whitespace)-first+1));
}

std::string normalizeTime(std::string_view text,bool numeric,bool date1904) {
    using namespace std::chrono;
    if(numeric) {
        double value{};
        const auto parsed=std::from_chars(text.data(),text.data()+text.size(),value);
        if(parsed.ec==std::errc{} && parsed.ptr==text.data()+text.size() && std::isfinite(value)) {
            if(value>=1 && value<=200000) return displaySerial(value,date1904);
            if(value>=0 && value<1e14 && std::floor(value)==value)
                return normalizeTime(std::to_string(static_cast<uint64_t>(value)));
        }
        return {};
    }
    auto cleaned=trim(text);
    for(const auto& [from,to]:std::array<std::pair<std::string_view,std::string_view>,3>{{{"年","-"},{"月","-"},{"日"," "}}}) {
        const auto position=cleaned.find(from);
        if(position!=cleaned.npos) cleaned.replace(position,from.size(),to);
    }
    static const std::regex separated(R"(^(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?:(?:T|\s+)(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?\s*$)");
    static const std::regex compact(R"(^(\d{4})(\d\d)(\d\d)(?:(\d\d)(\d\d)(\d\d))?$)");
    std::smatch match;
    if(!std::regex_match(cleaned,match,separated) && !std::regex_match(cleaned,match,compact)) return {};
    const auto part=[&](size_t n){return match[n].matched?std::stoi(match[n].str()):0;};
    if(!year_month_day{year(part(1)),month(unsigned(part(2))),day(unsigned(part(3)))}.ok() ||
       part(1)<1 || part(4)>23 || part(5)>59 || part(6)>59) return {};
    return std::format("{:04}-{:02}-{:02} {:02}:{:02}:{:02}",part(1),part(2),part(3),part(4),part(5),part(6));
}

std::string xmlEscape(std::string_view input) {
    std::string text;
    for(unsigned char ch:input) {
        switch(ch) {
        case '&': text+="&amp;"; break;
        case '<': text+="&lt;"; break;
        case '>': text+="&gt;"; break;
        case '"': text+="&quot;"; break;
        case '\'': text+="&apos;"; break;
        case '\r': text+="&#13;"; break;
        default:
            if(ch>=0x20 || ch=='\t' || ch=='\n') text+=static_cast<char>(ch);
            break;
        }
    }
    return text;
}

std::vector<Sheet> readWorkbook(const fs::path& source,const std::atomic<bool>& cancel) {
    if(!fs::is_regular_file(source) || fs::file_size(source)>96ULL*1024*1024)
        throw std::invalid_argument("请选择本机的 Excel 工作簿，文件不得超过 96 MiB。");
    Apartment apartment;
    if(_wcsicmp(source.extension().c_str(),L".xlsx")==0) return readXlsx(source,cancel);
    if(_wcsicmp(source.extension().c_str(),L".xls")==0) return readXls(source,cancel);
    throw std::invalid_argument("请选择 .xlsx 或 .xls 工作簿。");
}

void writePackage(const fs::path& target,const std::vector<Part>& parts,
                  const std::vector<Relationship>& relationships) {
    Apartment apartment;
    ComPtr<IOpcFactory> factory;
    check(CoCreateInstance(__uuidof(OpcFactory),nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory)),
          "无法初始化 Office 文件组件。");
    ComPtr<IOpcPackage> package;
    check(factory->CreatePackage(&package),"无法创建 Office 文件。");
    ComPtr<IOpcPartSet> contents;
    check(package->GetPartSet(&contents),"无法创建 Office 文件部件。");
    std::map<std::wstring,ComPtr<IOpcPart>> stored;
    for(const auto& part:parts) {
        ComPtr<IOpcPartUri> uri;
        ComPtr<IOpcPart> output;
        check(factory->CreatePartUri(part.name.c_str(),&uri),"Office 文件部件地址无效。");
        check(contents->CreatePart(uri.Get(),part.type.c_str(),OPC_COMPRESSION_NORMAL,&output),"无法创建 Office 文件部件。");
        ComPtr<IStream> stream;
        check(output->GetContentStream(&stream),"无法写入 Office 文件部件。");
        if(part.data.size()>ULONG_MAX) throw std::invalid_argument("Office 文件部件过大。");
        ULONG written{};
        check(stream->Write(part.data.data(),static_cast<ULONG>(part.data.size()),&written),"无法写入 Office 文件部件。");
        if(written!=part.data.size()) throw std::runtime_error("Office 文件部件写入不完整。");
        stored.emplace(part.name,std::move(output));
    }
    for(const auto& relation:relationships) {
        ComPtr<IOpcRelationshipSet> relations;
        if(relation.source.empty()) check(package->GetRelationshipSet(&relations),"无法配置 Office 文件关系。");
        else check(stored.at(relation.source)->GetRelationshipSet(&relations),"无法配置 Office 部件关系。");
        ComPtr<IOpcPartUri> targetUri;
        check(stored.at(relation.target)->GetName(&targetUri),"无法读取 Office 部件地址。");
        ComPtr<IOpcRelationship> result;
        const auto type=std::wstring(relationshipPrefix)+relation.type;
        check(relations->CreateRelationship(relation.id.c_str(),type.c_str(),targetUri.Get(),OPC_URI_TARGET_MODE_INTERNAL,&result),
              "无法写入 Office 文件关系。");
    }
    const auto temp=target.parent_path()/(L"~"+textPath(newId()).native()+L".tmp");
    try {
        ComPtr<IStream> output;
        check(factory->CreateStreamOnFile(temp.c_str(),OPC_STREAM_IO_WRITE,nullptr,FILE_ATTRIBUTE_NORMAL,&output),
              "无法创建 Office 文件。");
        check(factory->WritePackageToStream(package.Get(),OPC_WRITE_DEFAULT,output.Get()),"无法写入 Office 文件。");
        check(output->Commit(STGC_DEFAULT),"无法保存 Office 文件。");
        output.Reset();
        if(!MoveFileExW(temp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("无法替换导出文件，请关闭占用它的程序。");
    } catch(...) {
        std::error_code ignored;
        fs::remove(temp,ignored);
        throw;
    }
}

void writeWorkbook(const fs::path& target,const std::vector<ExportSheet>& sheets) {
    if(sheets.empty()) throw std::invalid_argument("没有可导出的工作表。");
    const std::wstring root=L"/xl/workbook.xml";
    const std::wstring styles=L"/xl/styles.xml";
    std::vector<Part> parts;
    std::vector<Relationship> relationships={{L"",root,L"rId1",L"officeDocument"},{root,styles,L"rStyles",L"styles"}};
    parts.push_back({styles,L"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml",
        R"(<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="Microsoft YaHei"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Microsoft YaHei"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1848A4"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFill="1" applyFont="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>)"});
    std::string workbook=R"(<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>)";
    for(size_t i=0;i<sheets.size();++i) {
        const auto& sheet=sheets[i];
        const auto number=std::to_string(i+1);
        const auto id=L"rId"+std::to_wstring(i+1);
        const auto name=L"/xl/worksheets/sheet"+std::to_wstring(i+1)+L".xml";
        workbook+="<sheet name=\""+xmlEscape(sheet.name)+"\" sheetId=\""+number+"\" r:id=\""+utf8(id)+"\"/>";
        std::string output=R"(<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols><col min="1" max="36" width="22" customWidth="1"/></cols><sheetData>)";
        for(size_t row=0;row<sheet.rows.size();++row) {
            const auto rowNumber=std::to_string(row+1);
            output+="<row r=\""+rowNumber+"\">";
            const auto& fields=sheet.rows[row];
            for(size_t column=0;column<fields.size();++column) {
                const auto& field=fields[column];
                if(field.is_null()) continue;
                output+="<c r=\""+columnName(column)+rowNumber+"\"";
                if(row==0) output+=" s=\"1\"";
                if(field.is_number()) output+="><v>"+field.dump()+"</v></c>";
                else if(field.is_object() && field.contains("date"))
                    output+=" t=\"d\"><v>"+xmlEscape(field.at("date").get_ref<const std::string&>())+"</v></c>";
                else output+=" t=\"inlineStr\"><is><t xml:space=\"preserve\">"+
                    xmlEscape(field.is_string()?field.get_ref<const std::string&>():field.dump())+"</t></is></c>";
            }
            output+="</row>";
        }
        output+="</sheetData></worksheet>";
        parts.push_back({name,L"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",std::move(output)});
        relationships.push_back({root,name,id,L"worksheet"});
    }
    workbook+="</sheets></workbook>";
    parts.push_back({root,L"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",std::move(workbook)});
    writePackage(target,parts,relationships);
}

}
